"""CPU derivative self-test. Run python prepare_model.py before this script.

This compares the PD world model to its own finite differences. Use
check_feedback.py separately to measure agreement with MuJoCo.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from check_feedback import _act, _derivatives
from demo import make_demo
from policy import HIST, XML, Library, append, offsets, proprio
from sim import state
from train import initialize


def verify_prior(wm, S, a):
    """Check all input columns of the joint error and velocity response."""
    q, dq, target = (x[:1].detach().requires_grad_(True) for x in (S[4], S[5], a))

    def prior(q, dq, target):
        return wm.prior(tuple(x[:1] for x in S[:4]) + (q, dq), target)

    torch.autograd.gradcheck(prior, (q, dq, target), eps=1.0e-6, rtol=1.0e-6, atol=1.0e-8)
    y = prior(q, dq, target)
    gq, gv, ga = torch.autograd.grad(y.square().sum(), (q, dq, target))
    torch.testing.assert_close(gq, -ga, atol=1.0e-12, rtol=1.0e-12)
    if ga.norm() < 1.0e-8 or gv.norm() < 1.0e-8:
        raise AssertionError("PD prior dropped a target or velocity gradient")
    print("PASS: PD prior d/da, d/dq, d/dqdot and opposite target/position gradients")


@torch.no_grad()
def centered(lib, fk, actor, wm, ix, first, mode, eps=1.0e-6):
    """Independently propagate both signs for each of the 22 action columns."""
    eye = torch.eye(22, dtype=first.dtype)
    action = (first[:, None] + eps * torch.cat((eye, -eye))).flatten(0, 1)
    frame = ix.repeat_interleave(44)
    S = state(lib.q[frame], lib.v[frame])
    h = proprio(S, S[4])[:, None].repeat(1, HIST, 1)
    off = offsets(len(frame), "cpu", 16)
    result = {}
    for k in range(1, 9):
        S = wm.step(S, action, None, action[:, :0])
        if k in (1, 8):
            p = fk(S)[0].reshape(len(ix), 44, 42)
            result[k] = (p[:, :22] - p[:, 22:]) / (2 * eps)
        if k < 8:
            h = append(h, S, action)
            action = _act(lib, fk, actor, S, h, frame + k, mode, off)
    return result


def main():
    fk, actor, wm, _ = initialize(42, "cpu", wm_kind="pd")
    with TemporaryDirectory() as directory:
        np.savez(Path(directory) / "squat.npz", **make_demo(XML))
        lib = Library(directory, fk, "cpu")
    for m in (fk, actor, wm):
        m.double().eval().requires_grad_(False)
    lib.q, lib.v, lib.P, lib.M = (x.double() for x in (lib.q, lib.v, lib.P, lib.M))
    ix, mode = torch.tensor([20, 67, 162]), 4
    S = state(lib.q[ix], lib.v[ix])
    h = proprio(S, S[4])[:, None].repeat(1, HIST, 1)
    a = _act(lib, fk, actor, S, h, ix, mode, offsets(len(ix), "cpu", 16))
    verify_prior(wm, S, a)
    J = _derivatives(lib, fk, actor, wm, ix, a, mode, 8)
    ref = centered(lib, fk, actor, wm, ix, a, mode)
    for k in (1, 8):
        torch.testing.assert_close(J[k], ref[k], atol=1.0e-7, rtol=1.0e-5)
        rel = (J[k] - ref[k]).norm() / ref[k].norm()
        if not torch.isfinite(rel) or rel > 1.0e-6:
            raise AssertionError(f"Bad relative Jacobian error at step {k}: {rel}")
        print(f"PASS: step {k}, full closed-loop Jacobian relative error {rel:.3g}")


if __name__ == "__main__":
    main()
