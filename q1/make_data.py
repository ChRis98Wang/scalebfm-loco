"""Build 50 Hz Q1 motion clips using the supplied MuJoCo q/qvel format.

Example: python make_data.py /path/to/motions /path/to/segment.npz
NPZ filenames retain source names. Always use fps inside the output file.
No ball, impact-force or feed-forward PD labels are exported.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
FPS = 50


def convert(src, model, dest):
    with np.load(src, allow_pickle=False) as z:
        q = z["q"].astype(np.float64)
        v = z["qvel"].astype(np.float64)
        hz = float(z["fps"].item())
        t = z["time_s"]
        joints = z["joint_names"]
        n = len(q)
        if n < 2 or q.shape != (n, 29) or v.shape != (n, 28):
            raise ValueError(f"{src}: expected q[T,29] and qvel[T,28]")
        if not (np.isfinite(q).all() and np.isfinite(v).all() and hz > 0):
            raise ValueError(f"{src}: invalid state or rate")
        np.testing.assert_array_equal(joints, [model.joint(i).name for i in range(1, model.njnt)])
        np.testing.assert_array_equal(
            z["body_names"], [model.body(i).name for i in range(1, model.nbody)]
        )
        np.testing.assert_allclose(t, np.arange(n) / hz, atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=-1), 1, atol=1e-6)
        np.testing.assert_allclose(q[:, 7:], z["joint_pos"], atol=2e-6)
        np.testing.assert_allclose(v[:, 6:], z["joint_vel"], atol=2e-5)
        xyz = z["body_pos_w"]
        # Verify world-space FK at all source frames before resampling.
        data = mujoco.MjData(model)
        err = 0.0
        for qi, xi in zip(q, xyz, strict=True):
            data.qpos[:] = qi
            mujoco.mj_kinematics(model, data)
            err = max(err, float(np.linalg.norm(data.xpos[1:] - xi, axis=-1).max()))
        if not np.isfinite(xyz).all() or err > 1e-5:
            raise ValueError(f"{src}: FK mismatch, max position error {err} m")
        rot = Rotation.from_quat(q[:, [4, 5, 6, 3]])
        omega_w = rot.apply(v[:, 3:6])
        np.testing.assert_allclose(omega_w, z["root_ang_vel"], atol=1e-5)
    if hz != FPS:
        ts = np.arange(1 + int(np.floor(t[-1] * FPS + 1e-9))) / FPS
        ts = np.minimum(ts, t[-1])
        r = Slerp(t, rot)(ts)
        q = interp1d(t, q, axis=0)(ts)
        q[:, 3:7] = r.as_quat()[:, [3, 0, 1, 2]]
        # Interpolate angular velocities in the common world frame, then
        # restore the MuJoCo free-joint local angular velocity.
        v = interp1d(t, v, axis=0)(ts)
        v[:, 3:6] = r.inv().apply(interp1d(t, omega_w, axis=0)(ts))
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / (src.stem + "_ctrl50.npz")
    if target.exists():
        raise FileExistsError(target)
    np.savez_compressed(target, q=q, vel=v, fps=FPS, joint_names=joints)
    print(f"{src.name}: {n} @ {hz:g} Hz -> {len(q)} @ {FPS} Hz, source FK max {err:.3e} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--xml", type=Path, default=HERE / "q1.xml")
    parser.add_argument("--out", type=Path, default=HERE / "data")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.xml))
    files = [f for p in args.sources for f in (sorted(p.glob("*.npz")) if p.is_dir() else [p])]
    if not files or len(set(f.name for f in files)) != len(files):
        parser.error("provide at least one clip with unique basename per input")
    for f in files:
        if f.resolve() == (args.out / f.name).resolve():
            parser.error("output directory must differ from input")
        convert(f, model, args.out)


if __name__ == "__main__":
    main()
