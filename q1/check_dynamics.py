"""Compare d(link xyz at step k)/d(first command) to centered MuJoCo differences.

Each later command is held fixed to the unperturbed policy rollout. No derivative
through that feedback is included in either Jacobian. A correlation near 1 alone
does not imply correct magnitudes or validate a policy.
"""

import argparse
import json
from pathlib import Path

import torch

from evaluate import load, roll, windows
from policy import ROOT, XML
from sim import Sim, state
from train import wm_rollout


def check(lib, fk, actor, wm, step, eps, mode):
    rows = windows(lib, max(step, 32))
    _, _, commands = roll(lib, fk, actor, rows, step)
    actions = commands[mode::8].clone()
    ix = torch.tensor([t for _, _, t in rows])
    q0, v0 = lib.q[ix], lib.v[ix]
    S0 = state(q0, v0)
    first = actions[:, 0].clone().requires_grad_()
    perturb = torch.cat([torch.eye(22), -torch.eye(22)]).double() * eps
    n = len(rows)
    sim = Sim(XML, n * 44)
    sim.reset(*(v.double().repeat_interleave(44, 0).numpy() for v in (q0, v0)))
    seq = torch.cat([first[:, None], actions[:, 1:]], dim=1)
    results = {}
    for k, predict in enumerate(wm_rollout(wm, S0, seq), start=1):
        target = actions[:, k - 1, None, :].double().expand(-1, 44, -1)
        if k == 1:
            target = target + perturb
        q, v = sim.step(target.reshape(-1, 22).numpy())
        if k not in (1, 8, step):
            continue
        measured = fk(state(torch.from_numpy(q), torch.from_numpy(v)))[0].reshape(n, 44, 42)
        fd = (measured[:, :22] - measured[:, 22:]) / (2 * eps)
        P = fk(predict)[0].reshape(n, 42)
        J = torch.stack(
            [torch.autograd.grad(col.sum(), first, retain_graph=True)[0] for col in P.unbind(-1)], dim=-1
        ).double()
        # Sim clips targets. Exclude columns whose perturbation touches a bound.
        valid = (first.detach() > actor.lo + eps) & (first.detach() < actor.hi - eps)
        J = (J * valid[:, :, None]).flatten(1)
        fd = (fd * valid[:, :, None]).flatten(1)
        cos = torch.nn.functional.cosine_similarity(J, fd)
        rel = (J - fd).norm(dim=1) / fd.norm(dim=1).clamp_min(1.0e-12)
        results[k] = dict(
            mean_cosine=float(cos.mean()),
            median_relative_error=float(rel.quantile(0.5)),
            cosine_per_window=cos.tolist(),
            relative_error_per_window=rel.tolist(),
        )
    return dict(
        mode_index=mode,
        epsilon_rad=eps,
        windows=[(r[0], r[1]) for r in rows],
        tested_action_columns=int(valid.sum()),
        steps=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("jacobian.json"))
    p.add_argument(
        "--actor-checkpoint", type=Path, help="use this common actor in place of the checkpoint actor"
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--pattern", default="*.npz")
    p.add_argument("--mode", type=int, choices=range(8), default=4)
    p.add_argument("--epsilon", type=float, default=0.001)
    p.add_argument("--steps", type=int, choices=[1, 8, 32], default=8)
    args = p.parse_args()
    if not 0 < args.epsilon < 0.05:
        p.error("expected 0 < epsilon < .05 rad")
    models = load(args.checkpoint, "cpu", args.data, args.pattern)
    if args.actor_checkpoint:
        models[2].load_state_dict(
            torch.load(args.actor_checkpoint, map_location="cpu", weights_only=True)["actor"]
        )
    result = check(*models, args.steps, args.epsilon, args.mode)
    result["checkpoint"] = str(args.checkpoint)
    result["actor_checkpoint"] = str(args.actor_checkpoint or args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2))
    for k, s in result["steps"].items():
        print(k, "steps: mean cosine", s["mean_cosine"], "median rel error", s["median_relative_error"])
