"""Exercise all eight masks on the same windows. No simulation reset within a window."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from policy import (
    HIST,
    MASKS,
    NAMES,
    ROOT,
    XML,
    Library,
    append,
    command,
    offsets,
    proprio,
)
from sim import Sim, state
from train import H, initialize, wm_rollout


def load(path, device, folder, pattern):
    ck = torch.load(path, map_location=device, weights_only=True) if path is not None else None
    kind = ck["config"].get("wm_kind", "absolute") if ck else "absolute"
    fk, actor, wm, critic = initialize(42, device, wm_kind=kind)
    if ck is not None:
        for key, m in (("actor", actor), ("wm", wm), ("critic", critic)):
            m.load_state_dict(ck[key])
    for m in (actor, wm, critic):
        m.eval().requires_grad_(False)
    return Library(folder, fk, device, pattern), fk, actor, wm


def windows(lib, length, stride=None):
    rows = []
    for name, (i, j) in zip(lib.names, lib.ranges):
        # Two general windows, with additional probes for long clips.
        headroom = j - i - length - 33
        if headroom < 0:
            continue
        if stride:
            rows.extend((name, k, i + k) for k in range(0, headroom + 1, stride))
            continue
        starts = [0, headroom // 2]
        if j - i >= 1500:
            starts += [265, 500, 1390]
        rows += [(name, k, i + k) for k in sorted(set(starts)) if k <= headroom]
    if not rows:
        raise ValueError("No valid windows")
    return rows


def check_mask(lib, fk, actor):
    ids = torch.tensor(
        [i for i, j in lib.ranges if j - i > 33], device=lib.q.device, dtype=torch.long
    ).repeat_interleave(8)
    if not len(ids):
        raise ValueError("At least one clip needs more than 33 frames")
    mask = MASKS.to(ids.device).repeat(len(ids) // 8, 1)
    off = offsets(len(ids), ids.device, 33)
    S = state(lib.q[ids], lib.v[ids])
    hist = proprio(S, S[4])[:, None].repeat(1, HIST, 1)
    B = fk(S)
    G, U = (g.clone().requires_grad_(True) for g in lib.goals(ids, off))

    def predict(g, u):
        return actor(hist, command(S, B, (g, u), mask, off))

    pred = predict(G, U)
    ok = mask[:, None, :, None]
    # Counterfactual 1: corrupt only hidden world targets. Counterfactual 2: missing values.
    changed = predict(
        torch.where(ok, G, torch.randn_like(G) * 5), torch.where(ok[..., None], U, torch.randn_like(U))
    )
    missing = predict(torch.where(ok, G, float("nan")), torch.where(ok[..., None], U, float("nan")))
    diff = torch.stack([(pred - x).abs().max() for x in (changed, missing)]).max()
    gp, gr = torch.autograd.grad((pred * torch.randn_like(pred)).sum(), (G, U))
    invisible = max(
        float(gp.masked_fill(ok, 0).abs().max()), float(gr.masked_fill(ok[..., None], 0).abs().max())
    )
    visible = float((gp.abs().flatten(1).sum(-1) + gr.abs().flatten(1).sum(-1)).min())
    assert torch.isfinite(pred).all() and float(diff.detach()) == 0 and invisible == 0 and visible > 0
    return dict(
        cases=len(ids),
        cases_with_hidden=int((~mask.all(1)).sum()),
        max_action_difference_rad=float(diff.detach()),
        hidden_vjp_max=invisible,
        visible_vjp_l1_min=visible,
    )


@torch.no_grad()
def roll(lib, fk, actor, rows, length):
    device = lib.q.device
    f = torch.tensor([r[2] for r in rows], device=device).repeat_interleave(8)
    b = len(f)
    masks = MASKS.to(device).repeat(len(rows), 1)
    off = offsets(b, device, 16)
    q, v = lib.q[f], lib.v[f]
    sim = Sim(XML, b)
    sim.reset(q.cpu().numpy(), v.cpu().numpy())
    S = state(q, v)
    hist = proprio(S, S[4])[:, None].repeat(1, HIST, 1)
    states, cmds, err, root, action_change = [S], [], [], [], []
    for t in range(length):
        a = actor(hist, command(S, fk(S), lib.goals(f + t, off), masks, off))
        action_change.append((a - hist[:, -1, -22:]).abs().mean(-1))
        q, v = sim.step(a.cpu().numpy())
        S = state(*(torch.as_tensor(x, dtype=torch.float32, device=device) for x in (q, v)))
        P, _ = fk(S)
        err.append((P - lib.P[f + t + 1]).norm(dim=-1))
        root.append((S[0] - lib.q[f + t + 1, :3]).norm(dim=-1))
        hist = append(hist, S, a)
        states.append(S)
        cmds.append(a)
    E = torch.stack(err, 1)
    values = dict(
        visible_mm=((E * masks[:, None]).sum(-1) / masks.sum(-1, keepdim=True)).mean(1) * 1000,
        all_mm=E.mean((1, 2)) * 1000,
        wrist_mm=E[:, :, [10, 13]].mean((1, 2)) * 1000,
        ankle_mm=E[:, :, [3, 6]].mean((1, 2)) * 1000,
        peak_pelvis_mm=torch.stack(root, 1).amax(1) * 1000,
        mean_target_change_rad=torch.stack(action_change).mean(0),
    )
    values = {k: v.reshape(-1, 8).cpu().numpy() for k, v in values.items()}

    def reduce_rows(selection):
        return {
            m: {k: float(v[selection, i].mean()) for k, v in values.items()} for i, m in enumerate(NAMES)
        }

    result = dict(
        window_steps=length,
        windows_per_mode=len(rows),
        cases=b,
        mean=reduce_rows(slice(None)),
        windows=[
            dict(clip=name, start_frame=t, by_mode=reduce_rows(j)) for j, (name, t, _) in enumerate(rows)
        ],
    )
    return result, states, torch.stack(cmds, 1)


def dynamics_check(fk, wm, states, actions):
    """Open-loop WM replay uses real measured state at t=0 and real applied commands only."""
    S0 = states[0]
    a0 = actions[:, 0].detach().clone().requires_grad_(True)
    seq = torch.cat((a0[:, None], actions[:, 1:]), 1)
    predictions = list(wm_rollout(wm, S0, seq))
    out = {}
    for k in (1, 8, 32):
        P = fk(predictions[k - 1])[0]
        actual = fk(states[k])[0]
        const = fk(S0)[0]
        grad = torch.autograd.grad(P[:, :, 2].mean(-1).sum(), a0, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and (grad.abs().sum() > 0)
        out[str(k)] = dict(
            prediction_mm=float((P - actual).norm(dim=-1).mean().detach() * 1000),
            frozen_state_mm=float((const - actual).norm(dim=-1).mean() * 1000),
            mean_z_grad_to_first_action_norm=float(grad.norm(dim=-1).mean()),
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("eval.json"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--pattern", default="*.npz")
    p.add_argument(
        "--stride", type=int, help="Evaluate a regular grid with this many frames between starts"
    )
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--chunk", type=int, default=16, help="windows per MuJoCo batch")
    args = p.parse_args()
    if args.stride is not None and args.stride < 1:
        p.error("stride must be positive")
    if args.chunk <= 0:
        p.error("chunk must be positive")
    if args.steps < H:
        p.error("Need 32 steps or more")
    lib, fk, actor, wm = load(args.checkpoint, args.device, args.data, args.pattern)
    check = check_mask(lib, fk, actor)
    rows = windows(lib, args.steps, args.stride)
    # Bound memory for multi-clip evaluation. Aggregate means by window count.
    parts = []
    for start in range(0, len(rows), args.chunk):
        batch = rows[start : start + args.chunk]
        part, states, actions = roll(lib, fk, actor, batch, args.steps)
        if args.checkpoint:
            part["wm_replay"] = dynamics_check(fk, wm, states, actions[:, :H])
        parts.append(part)
    result = dict(
        window_steps=args.steps,
        windows_per_mode=len(rows),
        cases=8 * len(rows),
        windows=[w for part in parts for w in part["windows"]],
    )
    for key in ("mean", "wm_replay") if args.checkpoint else ("mean",):
        result[key] = {
            k: {m: sum(p[key][k][m] * p["windows_per_mode"] for p in parts) / len(rows) for m in metrics}
            for k, metrics in parts[0][key].items()
        }
    result["mask_test"] = check
    result["stride"] = args.stride
    result["checkpoint"] = str(args.checkpoint)
    result["clips_without_window"] = [
        n for n, (i, j) in zip(lib.names, lib.ranges) if j - i < args.steps + 33
    ]
    result["mean_over_modes"] = {
        k: float(np.mean([v[k] for v in result["mean"].values()])) for k in result["mean"]["whole"]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in result.items() if k not in ("windows", "mean")}, indent=2))


if __name__ == "__main__":
    main()
