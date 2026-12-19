"""Closed-loop Q1 action sensitivity in the world model and CPU MuJoCo.

Perturb the first *applied* absolute command. After step 1 the same frozen
Actor runs independently in every trajectory with fresh FK, joint feedback,
and the trajectory's own state and applied-command history. Differentiate the
world model through that feedback. Compare to a centered MuJoCo difference
for each nonsaturated joint. Contact changes can make this difference
epsilon-dependent, so optionally repeat at half epsilon.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from evaluate import load, windows
from policy import HIST, MASKS, NAMES, ROOT, XML, append, command, offsets, proprio
from sim import Sim, state


def _act(lib, fk, actor, S, hist, frame, mode, off):
    ref = lib.goals(frame, off)
    mask = MASKS[mode].expand(len(frame), -1)
    return actor(hist, command(S, fk(S), ref, mask, off))


def _derivatives(lib, fk, actor, wm, ix, first, mode, steps):
    """Compute all 42 x 22 derivatives per example. No batch mixing in the policy."""
    S = state(lib.q[ix], lib.v[ix])
    hist = proprio(S, S[4])[:, None].repeat(1, HIST, 1)
    off = offsets(len(ix), "cpu", 16)
    a0 = first.detach().clone().requires_grad_(True)
    a = a0
    out = {}
    for k in range(1, steps + 1):
        S = wm.step(S, a, None, a[:, :0])
        if k in (1, 8, steps):
            points = fk(S)[0].flatten(1).sum(0)
            # Each output component can be differentiated for all independent
            # windows in one pass. No Jacobian is taken across resets.
            parts = [torch.autograd.grad(z, a0, retain_graph=True)[0] for z in points]
            out[k] = torch.stack(parts, -1).double()
        if k < steps:
            hist = append(hist, S, a)
            a = _act(lib, fk, actor, S, hist, ix + k, mode, off)
    return out


@torch.no_grad()
def _differences(lib, fk, actor, ix, first, mode, steps, eps):
    """Roll out both signs of each perturbation in separate MuJoCo data objects."""
    n = len(ix)
    perturb = torch.eye(22, dtype=torch.float64) * eps
    delta = torch.cat((perturb, -perturb))
    targets = first.double()[:, None, :] + delta
    ix = ix.repeat_interleave(44)
    off = offsets(len(ix), "cpu", 16)
    q0, v0 = lib.q[ix], lib.v[ix]
    sim = Sim(XML, len(ix))
    sim.reset(q0.double().numpy(), v0.double().numpy())
    hist = proprio(state(q0, v0), q0[:, 7:])[:, None].repeat(1, HIST, 1)
    a = targets.flatten(0, 1).clamp(actor.lo.double(), actor.hi.double())
    out = {}
    for k in range(1, steps + 1):
        q, v = (torch.from_numpy(x) for x in sim.step(a.numpy()))
        if k in (1, 8, steps):
            # Preserve double precision for the subtraction, as in check_dynamics.py.
            p = fk(state(q, v))[0].reshape(n, 44, 42)
            out[k] = (p[:, :22] - p[:, 22:]) / (2 * eps)
        if k < steps:
            S = state(q.float(), v.float())
            hist = append(hist, S, a.float())
            a = _act(lib, fk, actor, S, hist, ix + k, mode, off)
    return out


def _metrics(jac, fd, valid):
    x = (jac * valid[:, :, None]).flatten(1)
    y = (fd * valid[:, :, None]).flatten(1)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise FloatingPointError("Non-finite derivative")
    norm = y.norm(dim=1)
    if (norm < 1.0e-12).any():
        raise ValueError("Zero finite-difference response in at least one window")
    cos = F.cosine_similarity(x, y, eps=1.0e-12)
    rel = (x - y).norm(dim=1) / norm
    return dict(
        mean_cosine=float(cos.mean()),
        median_relative_error=float(rel.quantile(0.5)),
        cosine_per_window=cos.tolist(),
        relative_error_per_window=rel.tolist(),
        norm_ratio_per_window=(x.norm(dim=1) / norm).tolist(),
    )


def check(lib, fk, actor, wm, steps=32, eps=0.001, mode=4, chunk=8, sensitivity=False, stride=None):
    rows = windows(lib, max(32, steps), stride)
    keys = sorted({1, steps} | ({8} if steps >= 8 else set()))
    valid, jac, fd, half = [], [], [], []
    for start in range(0, len(rows), chunk):
        ix = torch.tensor([r[2] for r in rows[start : start + chunk]])
        S = state(lib.q[ix], lib.v[ix])
        hist = proprio(S, S[4])[:, None].repeat(1, HIST, 1)
        with torch.no_grad():
            first = _act(lib, fk, actor, S, hist, ix, mode, offsets(len(ix), "cpu", 16))
        # Exclude entire columns clipped at either sign, matching the open-loop check.
        valid.append((first > actor.lo + eps) & (first < actor.hi - eps))
        jac.append(_derivatives(lib, fk, actor, wm, ix, first, mode, steps))
        fd.append(_differences(lib, fk, actor, ix, first, mode, steps, eps))
        if sensitivity:
            half.append(_differences(lib, fk, actor, ix, first, mode, steps, eps / 2))
    valid = torch.cat(valid)
    result = dict(
        feedback="closed_loop",
        mode_index=mode,
        mode=NAMES[mode],
        epsilon_rad=eps,
        windows=[(r[0], r[1]) for r in rows],
        tested_action_columns=int(valid.sum()),
        columns_per_window=valid.sum(1).tolist(),
        steps={},
    )
    for k in keys:
        model, ref = [torch.cat([p[k] for p in parts]) for parts in (jac, fd)]
        result["steps"][k] = _metrics(model, ref, valid)
        if sensitivity:
            smaller = torch.cat([p[k] for p in half])
            result["steps"][k]["model_vs_half_epsilon"] = _metrics(model, smaller, valid)
            result["steps"][k]["epsilon_vs_half_epsilon"] = _metrics(ref, smaller, valid)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--actor-checkpoint", type=Path, help="freeze a common comparison actor across WM checkpoints"
    )
    p.add_argument("--output", type=Path, default=Path("feedback.json"))
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--pattern", default="*.npz")
    p.add_argument("--stride", type=int, help="spacing between window starts in frames")
    p.add_argument("--mode", type=int, choices=range(8), default=4)
    p.add_argument("--epsilon", type=float, default=0.001)
    p.add_argument("--steps", type=int, choices=[1, 8, 32], default=32)
    p.add_argument(
        "--chunk", type=int, default=8, help="windows per MuJoCo batch (44 worlds per window)"
    )
    p.add_argument(
        "--sensitivity", action="store_true", help="also test half epsilon and compare references"
    )
    args = p.parse_args()
    if args.stride is not None and args.stride < 1:
        p.error("stride must be positive")
    if not 0 < args.epsilon < 0.05 or args.chunk <= 0:
        p.error("expected 0 < epsilon < .05 rad and chunk > 0")
    torch.set_num_threads(1)
    lib, fk, actor, wm = load(args.checkpoint, "cpu", args.data, args.pattern)
    if args.actor_checkpoint is not None:
        actor.load_state_dict(
            torch.load(args.actor_checkpoint, map_location="cpu", weights_only=True)["actor"]
        )
        actor.eval().requires_grad_(False)
    result = check(
        lib,
        fk,
        actor,
        wm,
        args.steps,
        args.epsilon,
        args.mode,
        args.chunk,
        args.sensitivity,
        args.stride,
    )
    result["checkpoint"] = str(args.checkpoint)
    result["actor_checkpoint"] = str(args.actor_checkpoint or args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2))
    for k, s in result["steps"].items():
        print(k, "steps: mean cosine", s["mean_cosine"], "median rel error", s["median_relative_error"])
        if args.sensitivity:
            print("  FD consistency cosine", s["epsilon_vs_half_epsilon"]["mean_cosine"])
