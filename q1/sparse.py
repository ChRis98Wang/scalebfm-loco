"""One-stream sparse command adapter for simulation, with an eight-mode parity check."""

import argparse
from pathlib import Path
import torch
from fk import FK, TRACK
from policy import Actor, HIST, MASKS, NAMES, VISIBLE, XML, Library, append, command, offsets, proprio
from sim import state


class SparseController:
    """Only the requested world-frame targets are supplied. Call reset() at episode boundaries."""

    def __init__(self, checkpoint, device="cpu"):
        self.device = torch.device(device)
        self.fk = FK(XML).float().to(self.device)
        self.actor = Actor().to(self.device)
        weights = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(weights["actor"])
        self.actor.eval()
        self.reset()

    def reset(self):
        self.hist = self.previous = None

    @staticmethod
    def names(mode):
        return tuple(TRACK[i] for i in VISIBLE[NAMES.index(mode)])

    @torch.no_grad()
    def step(self, qpos, qvel, mode, positions, rotations, far=16, applied=None):
        """qpos[29], qvel[28], targets [6,n,3] / [6,n,3,3], offset [1..5,far].
        Order n = names(mode). Provide applied[22] when previous targets were overridden.
        Returns absolute joint targets in radians as a CPU numpy vector.
        """
        if type(far) is not int or not 6 <= far <= 33:
            raise ValueError("far must be an integer within [6,33]")
        mid = NAMES.index(mode)
        keys = list(VISIBLE[mid])

        def tensor(x, shape):
            x = torch.as_tensor(x, device=self.device, dtype=torch.float32)
            if tuple(x.shape) != shape or not torch.isfinite(x).all():
                raise ValueError(f"Expected finite numeric data with shape {shape}")
            return x

        q, v = tensor(qpos, (29,)), tensor(qvel, (28,))
        if abs(q[3:7].norm().item() - 1.0) > 1.0e-3:
            raise ValueError("Expected unit wxyz free-joint quaternion")
        S = state(q[None], v[None])
        P, R = tensor(positions, (6, len(keys), 3)), tensor(rotations, (6, len(keys), 3, 3))
        if (
            not torch.allclose(R.mT @ R, torch.eye(3, device=self.device), atol=1e-3)
            or (torch.linalg.det(R) < 0).any()
        ):
            raise ValueError("Target orientations must be rotation matrices")
        G = q.new_zeros(1, 6, 14, 3)
        U = q.new_zeros(1, 6, 14, 3, 3)
        G[0, :, keys, :] = P
        U[0, :, keys, :, :] = R
        mask = MASKS[mid : mid + 1].to(self.device)
        prev = (
            (S[4] if self.previous is None else self.previous)
            if applied is None
            else tensor(applied, (22,))[None]
        )
        if self.hist is None:
            h = proprio(S, prev)[:, None].repeat(1, HIST, 1)
        else:
            h = append(self.hist, S, prev)
        x = command(S, self.fk(S), (G, U), mask, offsets(1, self.device, far))
        a = self.actor(h, x)
        if not torch.isfinite(a).all():
            raise FloatingPointError("Non-finite policy output")
        self.hist, self.previous = h, a
        return a[0].cpu().numpy().copy()


@torch.no_grad()
def test(checkpoint, data):
    torch.set_num_threads(1)
    c = SparseController(checkpoint)
    lib = Library(data, c.fk, "cpu")
    i = next(i for i, j in lib.ranges if j - i > 24)
    off = offsets(1, "cpu", 16)
    for mid, mode in enumerate(NAMES):
        c.reset()
        ids = list(VISIBLE[mid])
        expected = hist = None
        for t in range(4):
            q, v = lib.q[i + t], lib.v[i + t]
            S = state(q[None], v[None])
            goal = lib.goals(torch.tensor([i + t]), off)
            P, R = [x[0].index_select(1, torch.tensor(ids)) for x in goal]
            a = c.step(q, v, mode, P, R)
            if t == 0:
                hist = proprio(S, S[4])[:, None].repeat(1, HIST, 1)
            else:
                hist = append(hist, S, expected)
            expected = c.actor(hist, command(S, c.fk(S), goal, MASKS[mid : mid + 1], off))
            torch.testing.assert_close(torch.from_numpy(a), expected[0], atol=1.0e-6, rtol=0.0)
    print("PASS: sparse interface and masked whole-reference inference agree for all eight modes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    test(args.checkpoint, args.data)
