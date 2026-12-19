"""Small reproducible Q1 experiment: CPU MuJoCo collection + PyTorch imagination."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dynamics import MODELS
from fk import FK
from mirror import augment
from party.networks import Critic
from party.objective import actor_objective
from policy import (
    CRITIC_DIM,
    HIST,
    MASKS,
    NAMES,
    ROOT,
    XML,
    Actor,
    Library,
    append,
    command,
    offsets,
    proprio,
    value_input,
)
from sim import Sim, state

K, H = 8, 32
GAMMA, LAM = 0.99, 0.95


def initialize(seed, device, threads=1, wm_kind="absolute"):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    fk = FK(XML).float().to(device)
    actor = Actor().to(device)
    wm = MODELS[wm_kind](22, 0, hidden=(192, 192, 192), structured=True, dt=0.02).to(device)
    wm.DRIFT_W = 0.55  # 10 semi-implicit substeps in 20 ms
    critic = Critic(CRITIC_DIM).to(device)
    return fk, actor, wm, critic


def idx(S, ix):
    return tuple(x[ix] for x in S)


def sampled_modes(n, device, mode):
    mid = torch.arange(n, device=device) % 8
    if mode == "mix":
        mid = (mid + torch.randint(8, (), device=device)) % 8
        mid = mid[torch.randperm(n, device=device)]
    else:
        mid.fill_(NAMES.index(mode))
    return MASKS.to(device)[mid]


@torch.no_grad()
def collect(sim, lib, fk, actor, steps, mode, noise):
    """A batch of reset-bounded segments. Each segment holds its own mask and time offsets."""
    device = lib.q.device
    n = sim.n
    start = lib.starts(n, steps + H + 33)
    mask, off = sampled_modes(n, device, mode), offsets(n, device)
    q, v = lib.q[start], lib.v[start]
    sim.reset(q.cpu().numpy(), v.cpu().numpy())
    S = state(q, v)
    prev = S[4]
    hist = proprio(S, prev)[:, None].repeat(1, HIST, 1)
    states, histories, actions = [S], [], []
    for t in range(steps):
        histories.append(hist)
        a = actor(hist, command(S, fk(S), lib.goals(start + t, off), mask, off))
        a = (a + noise * torch.randn_like(a)).clamp(actor.lo, actor.hi)
        q, v = sim.step(a.cpu().numpy())
        S = state(*(torch.as_tensor(x, dtype=torch.float32, device=device) for x in (q, v)))
        hist = append(hist, S, a)
        actions.append(a)
        states.append(S)
    return dict(
        S=tuple(torch.stack(z, 1) for z in zip(*states)),
        hist=torch.stack(histories, 1),
        a=torch.stack(actions, 1),
        start=start,
        mask=mask,
        off=off,
    )


def combine(replay):
    return {
        k: (
            tuple(torch.cat(z) for z in zip(*(b[k] for b in replay)))
            if k == "S"
            else torch.cat([b[k] for b in replay])
        )
        for k in replay[0]
    }


@torch.no_grad()
def update_norms(wm, b):
    S0, S1 = idx(b["S"], (slice(None), slice(None, -1))), idx(b["S"], (slice(None), slice(1, None)))
    a = b["a"]
    wm.in_norm.update(wm.inputs(S0, a, None, a[..., :0]))
    label = wm.targets(S0, S1)
    if hasattr(wm, "prior"):
        label = label - wm.prior(S0, a)
    wm.out_norm.update(label)
    wm.inc_norm.update(wm.increments(S0, S1))


def wm_rollout(wm, S, a):
    for t in range(a.shape[1]):
        S = wm.step(S, a[:, t], None, a[:, t, :0])
        yield S


def wm_loss(wm, b, batch, one_step_weight=0.0):
    a = b["a"]
    i = torch.randint(len(a), (batch,), device=a.device)
    j = torch.randint(a.shape[1] - K + 1, (batch,), device=a.device)
    win = j[:, None] + torch.arange(K, device=a.device)
    xs = list(wm_rollout(wm, idx(b["S"], (i, j)), a[i[:, None], win]))
    pred = tuple(torch.stack(z, 1) for z in zip(*xs))
    target = idx(b["S"], (i[:, None], win + 1))
    floors = a.new_tensor(
        [0.003] * 3 + [0.005] * 3 + [0.02] * 3 + [0.05] * 3 + [0.003] * 22 + [0.05] * 22
    )
    scale = torch.maximum(wm.inc_norm.std(), floors)
    loss = (wm.state_error(pred, target) / scale).square().mean()
    if one_step_weight:
        # Reuse all 8 observed states to supervise immediate response alongside
        # the original free-running window. No additional simulator samples.
        src = idx(b["S"], (i[:, None], win))
        cmds = a[i[:, None], win]
        forced = wm.step(src, cmds, None, cmds[..., :0])
        loss = loss + one_step_weight * (wm.state_error(forced, target) / scale).square().mean()
    return loss


def reward(body, S, lib, f, a, prev, mask, visible_weight):
    P, R = body
    pos = (P - lib.P[f]).square().sum(-1)
    angle = 0.5 * (R - lib.M[f]).square().sum((-1, -2))
    track = 0.7 * torch.exp(-pos / 0.0225) + 0.3 * torch.exp(-angle / 0.5)
    active = (track * mask).sum(-1) / mask.sum(-1)
    dense = track.mean(-1)
    # Penalize fast action changes and excess joint motion. All terms are differentiable.
    r = (
        (1 - visible_weight) * dense
        + visible_weight * active
        - 0.03 * (a - prev).square().mean(-1)
        - 0.0001 * S[5].square().mean(-1)
    )
    # Reference-relative soft failure accommodates kneeling.
    d = torch.sigmoid((pos.mean(-1) - 0.30**2) / 0.012)
    return r, d


def imagine(wm, actor, critic, fk, lib, b, batch, visible_weight):
    # One row per environment for the first block, so all 8 modes appear when possible.
    dev = b["a"].device
    n, steps = b["a"].shape[:2]
    i = (torch.arange(batch, device=dev) + torch.randint(n, (), device=dev)) % n
    j = torch.randint(steps, (batch,), device=dev)
    S, hist = idx(b["S"], (i, j)), b["hist"][i, j]
    f, mask, off = b["start"][i] + j, b["mask"][i], b["off"][i]
    body = fk(S)
    rewards, dones, inputs = [], [], []
    for t in range(H):
        with torch.no_grad():
            inputs.append(value_input(S, body, lib, f, mask))
        act = actor(hist, command(S, body, lib.goals(f, off), mask, off))
        S = wm.step(S, act, None, act[:, :0])
        body = fk(S)
        f = f + 1
        r, d = reward(body, S, lib, f, act, hist[:, -1, -22:], mask, visible_weight)
        rewards.append(r)
        dones.append(d)
        hist = append(hist, S, act)
    final = value_input(S, body, lib, f, mask)
    inputs.append(final.detach())
    X = torch.stack(inputs)
    R, D = torch.stack(rewards), torch.stack(dones)
    # Freeze critic weights outside this function, while retaining dV/dS_H.
    vboot = critic(final).clamp(-10, 10)
    J, _, surv = actor_objective(R, D, vboot, GAMMA)
    with torch.no_grad():
        V = critic(X).clamp(-10, 10)
        ret, ys = V[-1], []
        for t in reversed(range(H)):
            ret = R[t] + GAMMA * (1 - D[t]) * ((1 - LAM) * V[t + 1] + LAM * ret)
            ys.append(ret)
    return -J.mean() / H, X[:-1], torch.stack(ys[::-1]), surv.detach().mean()


def optimize(net, opt, loss):
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite objective")
    loss.backward()
    norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(norm)


def train(args):
    device = torch.device(args.device)
    ck = torch.load(args.init, map_location=device, weights_only=True) if args.init else None
    previous = ck["config"].get("wm_kind", "absolute") if ck else None
    if previous and args.wm_kind and args.wm_kind != previous:
        raise ValueError("Cannot change WM inputs while reusing a fitted world model")
    args.wm_kind = args.wm_kind or previous or "absolute"
    fk, actor, wm, critic = initialize(args.seed, device, args.threads, args.wm_kind)
    lib = Library(args.data, fk, device, args.pattern)
    if args.mirror:
        augment(lib, fk)
    sim = Sim(XML, args.envs)
    oa, ow, oc = [
        torch.optim.Adam(m.parameters(), lr=lr)
        for m, lr in ((actor, args.lr), (wm, 0.001), (critic, 0.0005))
    ]
    replay = []
    if args.init is not None:
        # Weight warm start only. The simulator, normalizer sample stream and optimizer schedule restart.
        for key, m in (("actor", actor), ("wm", wm), ("critic", critic)):
            m.load_state_dict(ck[key])
    if any((args.out / key).exists() for key in ("model.pt", "config.json", "train.jsonl")):
        raise FileExistsError("Experiment already exists. Choose a fresh --out directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update(clips=lib.names, frames=len(lib.q), wm_k=K, horizon=H)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    log = (args.out / "train.jsonl").open("w")
    t0 = time.monotonic()
    for it in range(1, args.iters + 1):
        segment = collect(sim, lib, fk, actor, args.steps, args.mode, args.noise)
        replay.append(segment)
        replay = replay[-args.replay :]
        b = combine(replay)
        update_norms(wm, segment)
        losses = []
        for k in range(args.wm_updates + (args.warmup if it == 1 else 0)):
            lw = wm_loss(wm, b, args.wm_batch, args.one_step_weight)
            optimize(wm, ow, lw)
            losses.append(float(lw.detach()))
        wm.requires_grad_(False)
        critic.requires_grad_(False)
        la, X, Y, surv = imagine(wm, actor, critic, fk, lib, b, args.batch, args.visible_weight)
        grad = optimize(actor, oa, la)
        assert all(p.grad is None for m in (wm, critic) for p in m.parameters())
        wm.requires_grad_(True)
        critic.requires_grad_(True)
        critic.norm.update(X)
        lv = (critic(X) - Y).square().mean()
        optimize(critic, oc, lv)
        row = dict(
            iteration=it,
            sim_steps=it * args.envs * args.steps,
            wm_loss_first=losses[0],
            wm_loss_last=losses[-1],
            actor_loss=float(la.detach()),
            critic_loss=float(lv.detach()),
            grad_norm=grad,
            imagined_survival=float(surv),
            seconds=round(time.monotonic() - t0, 2),
        )
        print(json.dumps(row), flush=True)
        print(json.dumps(row), file=log, flush=True)
        if it == args.iters or it % args.save_every == 0:
            torch.save(
                dict(
                    actor=actor.state_dict(),
                    wm=wm.state_dict(),
                    critic=critic.state_dict(),
                    iteration=it,
                    config=cfg,
                ),
                args.out / "model.pt",
            )
    log.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mirror", action="store_true", help="add left-right mirrored references at training time")
    p.add_argument(
        "--one-step-weight",
        type=float,
        default=0.0,
        help="add observed-state one-step supervision to 8-step unrolling",
    )
    p.add_argument(
        "--wm-kind",
        choices=tuple(MODELS),
        help="world model variant, defaults to absolute on new runs or inherits --init",
    )
    p.add_argument("--init", type=Path, help="load actor, WM and critic weights into a new run")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--pattern", default="*.npz", help="filename glob, e.g. '*walk*'")
    p.add_argument("--out", type=Path, default=Path("runs/demo"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--mode", choices=("mix",) + NAMES, default="mix")
    for name, num in dict(
        iters=5,
        seed=42,
        threads=1,
        envs=8,
        steps=16,
        replay=8,
        batch=16,
        wm_batch=32,
        warmup=20,
        wm_updates=4,
        save_every=50,
    ).items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=num)
    p.add_argument("--lr", type=float, default=0.00015)
    p.add_argument("--noise", type=float, default=0.05, help="rad, real collection only")
    p.add_argument(
        "--visible-weight",
        type=float,
        default=0.0,
        help="0 = all-body, 1 = only visible links for tracking",
    )
    args = p.parse_args()
    if (
        min(
            args.iters,
            args.envs,
            args.batch,
            args.wm_batch,
            args.wm_updates,
            args.save_every,
            args.replay,
        )
        < 1
        or args.steps < K
    ):
        p.error("positive counts and steps >= 8 required")
    if args.threads < 1 or args.lr <= 0:
        p.error("threads and learning rate must be positive")
    if (
        not 0 <= args.visible_weight <= 1
        or args.noise < 0
        or args.warmup < 0
        or args.one_step_weight < 0
    ):
        p.error("bad weight, noise or warmup")
    train(args)
