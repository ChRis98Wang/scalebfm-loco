"""Action parameterizations and a linear joint-response prior for PartyMimic on Q1."""

import mujoco
import numpy as np
import torch

from fk import FK
from party.networks import WorldModel, run_mlp
from party.rotations import mv3, yaw_mat
from policy import XML
from sim import KD, KP, Sim


class ErrorWorldModel(WorldModel):
    def inputs(self, S, a, a_prev, xi_n):
        # Keep both arguments differentiable on imagined states.
        return super().inputs(S, a - S[4], a_prev, xi_n)


def nominal_gain():
    """Map (target-q, qdot) to (velocity change, correction to semi-implicit drift).

    One free-floating mass matrix evaluated in a symmetric, slightly bent stance.
    Compute 44 linear basis responses once, independently of any motion library.
    """
    sim = Sim(XML, 1)
    m, d = sim.m, sim.data[0]
    d.qpos[7:] = [-0.30, 0, 0, 0.60, -0.30, 0] * 2 + [0, 0, -0.15, 0.20, 0, 0.5, -0.15, -0.20, 0, 0.5]
    mujoco.mj_forward(m, d)
    mass = np.empty((28, 28))
    mujoco.mj_fullM(m, mass, d.qM)
    inv = np.linalg.solve(mass, np.eye(28)[:, 6:]).T
    a, dq = np.split(np.eye(44), 2, axis=-1)
    v0 = np.concatenate((np.zeros((44, 6)), dq), axis=1)
    v, q = v0.copy(), np.zeros_like(v0)
    for _ in range(10):
        tau = KP * (a - q[:, 6:]) - KD * v[:, 6:]
        v += 0.002 * (tau @ inv)
        q += 0.002 * v
    dv = v - v0
    return torch.tensor(np.concatenate((dv, q - 0.02 * (v0 + 0.55 * dv)), axis=1), dtype=torch.float32)


class PDWorldModel(ErrorWorldModel):
    """Predict the residual around the nominal semi-implicit PD response.

    The prior omits gravity, torque clipping, contact, bias forces, and changes
    in inertia with pose. Only the real simulation uses these effects exactly.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.num_j != 22 or not self.structured or self.contact_modes or self.dt != 0.02:
            raise ValueError("PD prior requires the structured 22-joint Q1 model at 50 Hz")
        self.DRIFT_W = 0.55
        self.register_buffer("gain", nominal_gain())

    def prior(self, S, a):
        R = S[1]
        dv, dp = (torch.cat((a - S[4], S[5]), -1) @ self.gain).split(28, -1)
        # base translation corrections in the horizontal heading frame,
        # angular and velocity increments in the actual pelvis frame.
        trans = mv3(yaw_mat(R).mT, mv3(R, dp[..., :3]))
        return torch.cat((trans, dp[..., 3:6], dv[..., :6], dp[..., 6:], dv[..., 6:]), -1)

    def step_c(self, S, a, a_prev, xi_n):
        y = run_mlp(self.net, self.in_norm(self.inputs(S, a, a_prev, xi_n)))
        delta = self.prior(S, a) + y * self.out_norm.std() + self.out_norm.mean
        return self.integrate(S, delta), None


class FootModel(PDWorldModel):
    """Only geometry inferred from current state enters the world model."""

    def __init__(self, num_j, xi_dim, **kwargs):
        super().__init__(num_j, xi_dim + 10, **kwargs)
        self.fk = FK(XML).float()
        model = Sim(XML, 1).m
        sides = ("left", "right")
        feet = [[model.geom(f"{side}_ankle_roll_link_foot_{i}") for i in range(5)] for side in sides]
        self.register_buffer(
            "xyz", torch.tensor(np.array([[g.pos for g in foot] for foot in feet]), dtype=torch.float32)
        )
        if any(abs(g.size[0] - 0.002) > 1.0e-9 for foot in feet for g in foot):
            raise ValueError("Expected the 2 mm sphere model from prepare_model.py")

    def inputs(self, S, a, ap, xi):
        P, R = self.fk(S)
        # Project local sole spheres along the world vertical, with a smooth
        # saturation so high swing legs do not dominate the scaling.
        z = P[..., [3, 6], 2, None] + (R[..., [3, 6], 2, None, :] * self.xyz).sum(-1) - 0.002
        return super().inputs(S, a, ap, torch.cat([xi, torch.tanh(z.flatten(-2) / 0.04)], -1))


MODELS = {"absolute": WorldModel, "error": ErrorWorldModel, "pd": PDWorldModel, "foot": FootModel}
