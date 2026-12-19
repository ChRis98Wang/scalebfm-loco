"""Differentiable FK for Q1. Inputs and outputs use world-frame, column-vector rotations."""

from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn

TRACK = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


class FK(nn.Module):
    """Precompute local Rodrigues coefficients. All siblings run in one batch per level."""

    def __init__(self, xml, names=TRACK):
        super().__init__()
        m = mj.MjModel.from_xml_path(str(xml))
        root = m.body("pelvis").id
        if m.nq != 29 or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE or m.jnt_bodyid[0] != root:
            raise ValueError("Expected Q1 with a free pelvis and 22 hinge joints")
        self.names = tuple(names)
        if not self.names:
            raise ValueError("Expected at least one link name")
        ids = [m.body(name).id for name in self.names]
        live = set(ids)
        for i in ids:
            while i != root:
                i = int(m.body_parentid[i])
                if i == 0:
                    raise ValueError("Tracked body outside pelvis subtree")
                live.add(i)
        order, level, sizes = [root], [root], []
        while len(order) < len(live):
            children = sorted(i for i in live if m.body_parentid[i] in level)
            parents = [level.index(m.body_parentid[i]) for i in children]
            self.register_buffer("parent_" + str(len(sizes)), torch.tensor(parents))
            sizes.append(len(children))
            order.extend(children)
            level = children
        self.sizes = tuple(sizes)
        self.register_buffer("track", torch.tensor([order.index(i) for i in ids]))
        jidx, base, sine, cosine = [], [], [], []
        for i in order[1:]:
            j = m.body_jntadr[i]
            mat = np.empty(9)
            mj.mju_quat2Mat(mat, m.body_quat[i])
            R = mat.reshape(3, 3)
            if j < 0:  # fixed wrists
                jidx.append(0)
                K = np.zeros((3, 3))
            else:
                if (
                    m.body_jntnum[i] != 1
                    or m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE
                    or np.any(m.jnt_pos[j] != 0)
                ):
                    raise ValueError("Expected one origin-centered hinge per moving link")
                jidx.append(int(m.jnt_qposadr[j]) - 7)
                x, y, z = m.jnt_axis[j]
                K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
            base.append(R)
            sine.append(R @ K)
            cosine.append(R @ K @ K)
        self.register_buffer("joint", torch.tensor(jidx))
        for key, data in (
            ("q0", m.qpos0[7:]),
            ("offset", m.body_pos[order[1:]]),
            ("base", base),
            ("sine", sine),
            ("cosine", cosine),
        ):
            self.register_buffer(key, torch.tensor(np.asarray(data), dtype=torch.float64))

    def forward(self, S):
        p, R, _, _, q, _ = S
        if not self.sizes:
            return p.unsqueeze(-2).index_select(-2, self.track), R.unsqueeze(-3).index_select(
                -3, self.track
            )
        angle = (q - self.q0.to(q.dtype)).index_select(-1, self.joint)[..., None, None]
        local_R = (
            self.base.to(q.dtype)
            + self.sine.to(q.dtype) * angle.sin()
            + self.cosine.to(q.dtype) * (1.0 - angle.cos())
        )
        offsets = self.offset.to(q.dtype).expand(*q.shape[:-1], -1, -1)
        local = torch.cat((local_R, offsets.unsqueeze(-1)), -1)
        tr = torch.cat((R, p.unsqueeze(-1)), -1).unsqueeze(-3)
        layers = [tr]
        for i, links in enumerate(local.split(self.sizes, dim=-3)):
            parent = tr.index_select(-3, getattr(self, "parent_" + str(i)))
            x = parent[..., :3] @ links
            tr = torch.cat((x[..., :3], x[..., 3:] + parent[..., 3:]), -1)
            layers.append(tr)
        T = torch.cat(layers, dim=-3).index_select(-3, self.track)
        return T[..., 3], T[..., :3]


def check(xml, paths, device="cpu"):
    """Compare poses and the joint derivative of a random scalar to MuJoCo Jacobians."""
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    fk = FK(xml).to(device)
    qlist = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            if "tracking_body_names" in z:
                assert tuple(z["tracking_body_names"]) == TRACK
            q = z["q"]
            qlist.append(q[np.linspace(0, len(q) - 1, 32, dtype=int)])
    if not qlist:
        raise ValueError("Supply one or more Q1 npz files")
    q = np.concatenate(qlist)
    ids = [m.body(name).id for name in TRACK]
    rng = np.random.default_rng(177)
    a, b = rng.normal(size=(2, len(q), len(ids), 3))
    P, R, J = [], [], []
    jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
    for i, pose in enumerate(q):
        d.qpos[:] = pose
        mj.mj_forward(m, d)
        P.append(d.xpos[ids].copy())
        R.append(d.xmat[ids].reshape(-1, 3, 3).copy())
        grad = np.zeros(22)
        for k, link in enumerate(ids):
            mj.mj_jacBody(m, d, jp, jr, link)
            axis = R[-1][k, :, 0]
            grad += a[i, k] @ jp[:, 6:] + np.cross(axis, b[i, k]) @ jr[:, 6:]
        J.append(grad)
    for dtype, tol in ((torch.float64, 1e-10), (torch.float32, 3e-5)):

        def tensor(x, dtype=dtype):
            t = torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
            return t.reshape(-1, 8, *t.shape[1:])

        joints = tensor(q[:, 7:]).requires_grad_(True)
        p, r = fk((tensor(q[:, :3]), tensor(np.array(R)[:, 0]), None, None, joints, None))
        loss = (p * tensor(a)).sum() + (r[..., 0] * tensor(b)).sum()
        (grad,) = torch.autograd.grad(loss, joints)
        errors = [(x - tensor(y)).abs().max().item() for x, y in ((p, P), (r, R), (grad, J))]
        print(
            f"{device} {dtype} frames={len(q)} max_abs_Δxyz_m={errors[0]:.3g} "
            f"max_abs_ΔR={errors[1]:.3g} max_abs_Δjoint_grad={errors[2]:.3g}"
        )
        assert all(e < tol for e in errors), errors


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("motions", nargs="*", type=Path)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    check(here / "q1.xml", args.motions or sorted((here / "data").glob("*.npz")), args.device)
