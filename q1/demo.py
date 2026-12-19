"""Generate one synthetic Q1 reference for a training smoke test.

Stand 1 s, lower pelvis 3 cm in 1 s, pause 1 s, reverse and stand 1 s.
The clip is a kinematic reference, not a tested controller or hardware command.
No recorded motions, learned weights or original mesh files are used.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
FPS = 50


def make_demo(xml):
    model = mujoco.MjModel.from_xml_path(str(xml))
    if (model.nq, model.nv) != (29, 28):
        raise ValueError("Expected Q1 V3 22-DoF robot")
    data = mujoco.MjData(model)
    ids = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    feet = np.array([[-0.015, 0.092, 0.0411], [-0.015, -0.092, 0.0411]])
    angles = np.array([-0.3, 0.0, 0.0, 0.6, -0.3, 0.0] * 2)
    data.qpos[:7] = [0, 0, 0.41, 1, 0, 0, 0]
    data.qpos[19:] = [0, 0, -0.15, 0.20, 0, 0.5, -0.15, -0.20, 0, 0.5]
    bounds = model.jnt_range[1:13].T

    def residual(x):
        data.qpos[7:19] = x
        mujoco.mj_kinematics(model, data)
        pos = data.xpos[ids] - feet
        rot = Rotation.from_matrix(data.xmat[ids].reshape(2, 3, 3)).as_rotvec()
        return np.r_[pos.ravel(), 0.1 * rot.ravel()]

    poses = []
    for t in np.linspace(0.0, 1.0, FPS + 1):
        smooth = t**3 * (10.0 - 15.0 * t + 6.0 * t * t)
        data.qpos[2] = 0.41 - 0.03 * smooth
        sol = least_squares(residual, angles, bounds=bounds, gtol=1e-12, ftol=1e-12)
        if not sol.success or np.abs(residual(sol.x)).max() > 1e-7:
            raise ValueError(f"Foot alignment failed at t={t}")
        angles = sol.x
        poses.append(data.qpos.copy())
    q = np.array([poses[0]] * FPS + poses + [poses[-1]] * FPS + poses[-2::-1] + [poses[0]] * FPS)
    lo, hi = model.jnt_range[1:].T
    if np.any((q[:, 7:] < lo) | (q[:, 7:] > hi)):
        raise ValueError("Joint limit exceeded")
    v = np.zeros((len(q), model.nv))
    for i in range(1, len(q) - 1):
        mujoco.mj_differentiatePos(model, v[i], 2.0 / FPS, q[i - 1], q[i + 1])
    return {
        "q": q,
        "vel": v,
        "fps": FPS,
        "joint_names": np.array([model.joint(i).name for i in range(1, model.njnt)]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, default=ROOT / "q1.xml")
    parser.add_argument("--out", type=Path, default=ROOT / "demo_data" / "stand_squat.npz")
    args = parser.parse_args()
    if args.out.suffix != ".npz":
        parser.error("--out must name a .npz file")
    if args.out.exists():
        parser.error(f"Refusing to overwrite {args.out}. Choose another --out to regenerate.")
    clip = make_demo(args.xml)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez_compressed(f, **clip)
    print(f"Wrote {args.out}: {len(clip['q'])} frames at {FPS} Hz")


if __name__ == "__main__":
    main()
