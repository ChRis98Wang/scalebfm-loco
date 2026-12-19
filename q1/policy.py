"""Q1 policy. All reference data enter through the masked task tensor."""

from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from party.mdp import invariant_features
from party.rotations import mat_to_6d, mv3
from sim import state

ROOT = Path(__file__).resolve().parent
XML = ROOT / "q1.xml"
NAMES = ("root", "hands", "root_hands", "ends", "root_ends", "upper", "root_upper", "whole")
VISIBLE = (
    (0,),
    (10, 13),
    (0, 10, 13),
    (3, 6, 10, 13),
    (0, 3, 6, 10, 13),
    (8, 9, 10, 11, 12, 13),
    (0, 8, 9, 10, 11, 12, 13),
    tuple(range(14)),
)
MASKS = torch.tensor([[j in row for j in range(14)] for row in VISIBLE], dtype=torch.bool)
HIST = 3
CRITIC_DIM = 57 + 14 * 9 + 14


class Library:
    """Precompute motion FK once. start indices never cross a clip boundary."""

    def __init__(self, folder, fk, device, pattern="*.npz"):
        mj = mujoco.MjModel.from_xml_path(str(XML))
        joint_names = [mj.joint(i).name for i in range(1, 23)]
        qs, vs, self.names, self.ranges = [], [], [], []
        end = 0
        for path in sorted(Path(folder).glob(pattern)):
            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(joint_names, z["joint_names"])
                q, v = z["q"], z["vel"]
                if (
                    z["fps"].item() != 50
                    or q.shape != (len(q), 29)
                    or v.shape != (len(q), 28)
                    or not np.isfinite(q).all()
                    or not np.isfinite(v).all()
                ):
                    raise ValueError("Bad Q1 motion: " + path.name)
                np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=-1), 1, atol=1e-5)
                self.names.append(path.stem)
                self.ranges.append((end, end + len(q)))
                end += len(q)
                qs.append(q)
                vs.append(v)
        if not qs:
            raise ValueError(f"No {pattern} in {folder}")
        self.q, self.v = [
            torch.as_tensor(np.concatenate(z), device=device, dtype=torch.float32) for z in (qs, vs)
        ]
        self.P, self.M = fk(state(self.q, self.v))

    def starts(self, n, margin):
        valid = [
            torch.arange(i, j - margin, device=self.q.device) for i, j in self.ranges if j - i > margin
        ]
        if not valid:
            raise ValueError("No clip long enough for rollout + reference lookahead")
        ids = torch.cat(valid)
        return ids[torch.randint(len(ids), (n,), device=ids.device)]

    def goals(self, f, offsets):
        ix = f[:, None] + offsets
        return self.P[ix], self.M[ix]


def offsets(n, device, far=None):
    near = torch.arange(1, 6, device=device).expand(n, -1)
    last = torch.randint(6, 34, (n, 1), device=device) if far is None else near.new_full((n, 1), far)
    return torch.cat((near, last), -1)


def proprio(S, prev):
    _, R, _, w, q, dq = S
    # The last 22 values form a separate previous-action token. No clip history.
    return torch.cat((0.2 * mv3(R.mT, w), -R[..., 2, :], q, 0.08 * dq, prev), -1)


def append(hist, S, prev):
    return torch.cat((hist[:, 1:], proprio(S, prev)[:, None]), 1)


def command(S, body, goal, mask, off):
    """6 x 267. World targets transformed with *measured* robot pose, never reference pelvis."""
    p, R = S[:2]
    P, M = body
    G, U = goal
    ok = mask[:, None, :, None]
    # Sanitize *before* transformations. Even a missing target filled with NaNs must be safe.
    G = torch.where(ok, G, 0.0)
    U = torch.where(ok[..., None], U, 0.0)
    B = R[:, None, None].mT
    goal_p = mv3(B, G - p[:, None, None])
    err_p = mv3(B, G - P[:, None])
    goal_R = B @ U
    err_R = goal_R @ M[:, None].mT @ R[:, None, None]
    per_link = torch.cat((goal_p, err_p, mat_to_6d(goal_R), mat_to_6d(err_R)), -1)
    feats = torch.where(ok, per_link, 0.0).flatten(2)
    return torch.cat(
        (feats, mask[:, None].expand(-1, off.shape[1], -1).to(feats), off[:, :, None] * 0.02), -1
    )


def value_input(S, body, lib, f, mask):
    # Full-body next reference is supervised information, never passed to the actor.
    P, M = body
    B = S[1][:, None].mT
    pos = mv3(B, lib.P[f + 1] - P)
    rot = mat_to_6d(B @ lib.M[f + 1] @ M.mT @ S[1][:, None])
    return torch.cat((invariant_features(S), torch.cat((pos, rot), -1).flatten(1), mask.to(pos)), -1)


class Actor(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.obs = nn.Linear(50, width)
        self.act = nn.Linear(22, width)
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.time = nn.Parameter(torch.randn(1, 2 * HIST + 1, width) * 0.02)
        self.hist = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.goal = nn.Sequential(nn.Linear(267, width), nn.LayerNorm(width), nn.GELU())
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 128), nn.ELU(), nn.Linear(128, 22)
        )
        nn.init.orthogonal_(self.head[-1].weight, gain=0.1)
        nn.init.zeros_(self.head[-1].bias)
        m = mujoco.MjModel.from_xml_path(str(XML))
        self.register_buffer("lo", torch.tensor(m.jnt_range[1:, 0], dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(m.jnt_range[1:, 1], dtype=torch.float32))

    def forward(self, hist, cmd):
        o, a = hist.split((50, 22), -1)
        h = torch.stack((self.act(a), self.obs(o)), 2).flatten(1, 2)
        h = torch.cat((h, self.query.expand(len(h), 1, -1)), 1) + self.time
        z = self.hist(h)[:, -1:]
        g = self.goal(cmd)
        z = z + self.cross(z, g, g, need_weights=False)[0]
        # q_measured + bounded offset in radians. No reference-joint or unmasked IK skip.
        target = o[:, -1, 6:28] + 0.55 * torch.tanh(self.head(z[:, 0]))
        return torch.clamp(target, min=self.lo, max=self.hi)
