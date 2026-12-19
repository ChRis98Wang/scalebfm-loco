"""CPU MuJoCo rollouts for Q1. Absolute target angles, radians. No auto-reset."""

import mujoco
import numpy as np
import torch

# Simulation tuning. Explicit qfrc_applied
# bypasses the XML's joint actuator limits, so clamp torques here too.
KP = np.array([80.0, 80.0, 80.0, 80.0, 60.0, 60.0] * 2 + [80.0, 80.0] + [38.0] * 8)
KD = np.array([3.0, 3.0, 3.0, 3.0, 2.0, 2.0] * 2 + [3.5, 3.0] + [1.5] * 8)
LIMIT = np.array([36.0, 36.0, 36.0, 36.0, 21.0, 21.0] * 2 + [36.0, 36.0] + [21.0] * 8)


def state(q: torch.Tensor, v: torch.Tensor):
    """(...,29) qpos, (...,28) qvel -> PartyMimic tuple in world coordinates."""
    w, x, y, z = torch.nn.functional.normalize(q[..., 3:7], dim=-1).unbind(-1)
    R = torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)
    omega = (R @ v[..., 3:6, None]).squeeze(-1)
    return q[..., :3], R, v[..., :3], omega, q[..., 7:], v[..., 6:]


class Sim:
    """One model, n independent data objects. No ball or external forces."""

    def __init__(self, xml, n):
        self.n = n
        self.m = self.model = m = mujoco.MjModel.from_xml_path(str(xml))
        if (m.nq, m.nv, m.nu) != (29, 28, 0) or n < 1:
            raise ValueError("Expected the supplied Q1 XML and n >= 1")
        m.opt.timestep = 0.002
        # Approximate reflected motor inertia for this simulation.
        m.dof_armature[6:] = 0.002
        self.data = [mujoco.MjData(m) for _ in range(n)]
        mujoco.mj_setConst(m, self.data[0])
        self.lo, self.hi = m.jnt_range[1:].T
        self._ready = False

    def reset(self, q, v):
        if q.shape != (self.n, 29) or v.shape != (self.n, 28):
            raise ValueError("Expected q[n,29], v[n,28]")
        if not (
            np.isfinite(q).all()
            and np.isfinite(v).all()
            and np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1.0, atol=1e-4)
        ):
            raise ValueError("Non-finite state or invalid quaternion")
        for d, qi, vi in zip(self.data, q, v):
            mujoco.mj_resetData(self.m, d)
            d.qpos[:] = qi
            d.qvel[:] = vi
            mujoco.mj_normalizeQuat(self.m, d.qpos)
            mujoco.mj_forward(self.m, d)
        self._ready = True

    def step(self, target):
        if not self._ready:
            raise RuntimeError("Call reset(q,v) before step")
        if target.shape != (self.n, 22) or not np.isfinite(target).all():
            raise ValueError("Expected finite target[n,22]")
        targets = np.clip(target, self.lo, self.hi)
        for d, goal in zip(self.data, targets):
            for _ in range(10):
                tau = KP * (goal - d.qpos[7:]) - KD * d.qvel[6:]
                np.clip(tau, -LIMIT, LIMIT, out=d.qfrc_applied[6:])
                mujoco.mj_step(self.m, d)
            if any(
                d.warning[i].number
                for i in (
                    mujoco.mjtWarning.mjWARN_BADQPOS,
                    mujoco.mjtWarning.mjWARN_BADQVEL,
                    mujoco.mjtWarning.mjWARN_BADQACC,
                )
            ):
                raise FloatingPointError("MuJoCo reported invalid state")
        return np.stack([d.qpos for d in self.data]), np.stack([d.qvel for d in self.data])
