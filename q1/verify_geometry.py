"""Check Q1 flat-ground geometry and its gradients without a motion library."""

import mujoco as mj
import numpy as np
import torch

from fk import FK
from mirror import reflect
from policy import XML
from sim import state
from train import initialize


def check_mirror(fk, m, q, rng):
    v = rng.normal(size=(len(q), m.nv))
    Q, V = torch.tensor(q), torch.tensor(v)
    reflected = reflect(Q, V)
    for actual, expected in zip(reflect(*reflected), (Q, V)):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # The mirror must commute with a MuJoCo tangent step. In particular,
    # the free joint's angular velocity is axial and in pelvis coordinates.
    def advance(q, v):
        out = q.clone()
        for qi, vi in zip(out.numpy(), v.numpy()):
            mj.mj_integratePos(m, qi, vi, 0.02)
        return out

    torch.testing.assert_close(advance(*reflected), reflect(advance(Q, V), V)[0], atol=1e-12, rtol=0)
    swap = [0, 4, 5, 6, 1, 2, 3, 7, 11, 12, 13, 8, 9, 10]
    D = Q.new_tensor([1, -1, 1])
    P, R = fk(state(Q, V))
    mirrored_pos, mirrored_rot = fk(state(*reflected))
    torch.testing.assert_close(mirrored_pos, P[:, swap] * D, atol=1e-6, rtol=0)
    torch.testing.assert_close(mirrored_rot, R[:, swap] * D * D[:, None], atol=1e-6, rtol=0)
    print("PASS: double reflection, MuJoCo velocity integration and all 14 tracking poses")


def main():
    fk, _, wm, _ = initialize(42, "cpu", wm_kind="body")
    m = mj.MjModel.from_xml_path(str(XML))
    d = mj.MjData(m)
    rng = np.random.default_rng(124)
    q = np.repeat(m.qpos0[None], 64, axis=0)
    q[1:, 2] = rng.uniform(0.08, 0.65, 63)
    q[1:, 3:7] = rng.normal(size=(63, 4))
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q[1:, 7:] = rng.uniform(*m.jnt_range[1:].T, size=(63, 22))
    check_mirror(fk.double(), m, q, rng)
    ref = []
    assert sorted(wm.geom_ids) == list(range(1, m.ngeom))
    for pose in q:
        d.qpos[:] = pose
        mj.mj_forward(m, d)
        ref.append([mj.mj_geomDistance(m, d, 0, i, 5, None) for i in wm.geom_ids])
    # Include a time axis, as used by the replay normalizer.
    Q = torch.tensor(q, dtype=torch.float32).reshape(8, 8, m.nq)
    V = torch.zeros(8, 8, m.nv)
    S = state(Q, V)
    p, R = FK(XML, ("pelvis",))(S)
    torch.testing.assert_close(p.squeeze(-2), S[0])
    torch.testing.assert_close(R.squeeze(-3), S[1])
    gap = wm.clearance(S)
    expected = torch.tensor(ref, dtype=gap.dtype).reshape_as(gap)
    # Smoothing changes the exact support by at most a few micrometers.
    torch.testing.assert_close(gap, expected, atol=1.0e-5, rtol=0)
    print(f"PASS: {gap.numel()} signed clearances, max error {(gap - expected).abs().max():.3g} m")

    wm.double()
    v = torch.zeros(1, m.nv, dtype=torch.float64)
    x = torch.tensor(q[17:18]).requires_grad_()
    torch.autograd.gradcheck(lambda z: wm.clearance(state(z, v)), (x,))
    print("PASS: clearance derivatives w.r.t. position, normalized quaternion and joints")


if __name__ == "__main__":
    main()
