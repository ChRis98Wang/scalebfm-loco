"""Compare open-loop world models on identical actor commands and MuJoCo trajectories.

At step 8, nonfoot_at_8 includes any non-foot floor contact, including simultaneous
foot contact. Its complement includes airborne cases. Membership stays fixed at
all reported steps. This retrospective split is never used as a model input.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import torch

from evaluate import load, roll, windows
from policy import NAMES, ROOT, XML
from train import initialize, wm_rollout

STEPS = (1, 8, 16, 24, 32)
GROUPS = ("all", "nonfoot_at_8", "other_at_8")
FEET = {"left_ankle_roll_link", "right_ankle_roll_link"}


def load_world(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    kind = ck["config"].get("wm_kind", "absolute")
    _, _, wm, _ = initialize(42, device, wm_kind=kind)
    wm.load_state_dict(ck["wm"])
    groups = {g: {k: Counter() for k in STEPS} for g in GROUPS}
    info = dict(wm_kind=kind, iteration=ck.get("iteration"), groups=groups)
    return wm.eval().requires_grad_(False), info


def ground_contacts(model, data, state):
    """Recompute contacts at the sampled post-step pose, once per body per case."""
    floor = model.geom("floor").id
    p, R, _, _, q, _ = state
    rows = []
    for pos, rot, joints in zip(p.cpu().numpy(), R.double().cpu().numpy(), q.cpu().numpy()):
        data.qpos[:3] = pos
        mj.mju_mat2Quat(data.qpos[3:7], rot.flatten())
        data.qpos[7:] = joints
        mj.mj_fwdPosition(model, data)
        bodies = set()
        for contact in data.contact:
            a, b = contact.geom
            if a == floor or b == floor:
                geom = b if a == floor else a
                bodies.add(model.body(model.geom_bodyid[geom]).name)
        rows.append(bodies)
    return rows


def contact_split(model, data, states, contacts):
    for k in STEPS:
        rows = ground_contacts(model, data, states[k])
        for bodies in rows:
            contacts[k]["by_body"].update(sorted(bodies))
            category = "nonfoot" if bodies - FEET else ("feet_only" if bodies else "airborne")
            contacts[k][category] += 1
        if k == 8:
            nonfoot = torch.tensor([bool(bodies - FEET) for bodies in rows])
    return dict(all=torch.ones_like(nonfoot), nonfoot_at_8=nonfoot, other_at_8=~nonfoot)


def points(fk, state):
    p, R = state[:2]
    P = fk(state)[0]
    # Independently remove the position and full orientation of each pelvis.
    return P, (P - p[:, None]) @ R


def errors(fk, pred, actual, target_points):
    P, local = points(fk, pred)
    Q, target_local = target_points
    delta = (pred[0] - actual[0]) * 1000
    # Trace of R_pred.T @ R_actual gives the SO(3) geodesic angle.
    cosine = ((pred[1] * actual[1]).sum((-1, -2)) - 1) / 2
    return dict(
        world_mm=(P - Q).norm(dim=-1).mean(1) * 1000,
        local_mm=(local - target_local).norm(dim=-1).mean(1) * 1000,
        root_mm=delta.norm(dim=-1),
        root_x_mm=delta[:, 0].abs(),
        root_y_mm=delta[:, 1].abs(),
        root_z_mm=delta[:, 2].abs(),
        root_deg=cosine.clamp(-1, 1).acos().rad2deg(),
        joint_mae_deg=(pred[4] - actual[4]).abs().mean(1).rad2deg(),
    )


@torch.no_grad()
def compare(args):
    lib, fk, actor, _ = load(args.actor_checkpoint, args.device, args.data, args.pattern)
    rows = windows(lib, STEPS[-1], args.stride)
    model = mj.MjModel.from_xml_path(str(XML))
    data = mj.MjData(model)
    worlds, reports = {}, {}
    for path in args.models:
        worlds[path], reports[path] = load_world(path, args.device)
    counts = {g: 0 for g in GROUPS}
    contacts = {k: dict(by_body=Counter(), nonfoot=0, feet_only=0, airborne=0) for k in STEPS}
    for start in range(0, len(rows), args.chunk):
        batch = rows[start : start + args.chunk]
        _, states, actions = roll(lib, fk, actor, batch, STEPS[-1])
        split = contact_split(model, data, states, contacts)
        targets = {k: points(fk, states[k]) for k in STEPS}
        for group, mask in split.items():
            counts[group] += int(mask.sum())
        for path, wm in worlds.items():
            groups = reports[path]["groups"]
            for k, pred in enumerate(wm_rollout(wm, states[0], actions), 1):
                if k not in STEPS:
                    continue
                metrics = errors(fk, pred, states[k], targets[k])
                values = torch.stack(list(metrics.values()), dim=1).double().cpu()
                for group, mask in split.items():
                    groups[group][k].update(dict(zip(metrics, values[mask].sum(0).tolist())))

    # Weight cases equally even when contact prevalence differs between batches.
    for report in reports.values():
        for group, steps in report["groups"].items():
            n = counts[group]
            for k, totals in steps.items():
                steps[k] = {key: val / n for key, val in totals.items()} if n else None
    return dict(
        actor_checkpoint=args.actor_checkpoint,
        data=str(args.data),
        pattern=args.pattern,
        stride=args.stride,
        steps=STEPS,
        modes=NAMES,
        windows_per_mode=len(rows),
        cases=counts["all"],
        group_cases=counts,
        contacts=contacts,
        models=reports,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-checkpoint", required=True)
    parser.add_argument("--models", nargs="+", required=True, help="World model checkpoint paths")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--pattern", default="*.npz")
    parser.add_argument("--stride", type=int, help="Frames between windows, as in evaluate.py")
    parser.add_argument("--chunk", type=int, default=16, help="Windows per MuJoCo batch")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="Write JSON here, default stdout")
    args = parser.parse_args()
    if args.chunk < 1 or (args.stride is not None and args.stride < 1):
        parser.error("chunk and stride must be positive")
    if len(set(args.models)) != len(args.models):
        parser.error("provide each checkpoint once")
    result = compare(args)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"{args.output}: {result['group_cases']}")


if __name__ == "__main__":
    main()
