"""Import Q1 v3 reference motions from https://github.com/ChRis98Wang/frax-q1.

    python from_frax.py /path/to/npz/walk2_subject3.npz --out data
    python from_frax.py --dataset /path/to/sealed --split train --out train_data
    python from_frax.py --dataset /path/to/sealed --split eval --out eval_data
    python from_frax.py --self-test

Direct NPZ import treats the entire archive as raw, unverified motion. For the
dataset route, run q1-frax-seal --verify-only --dataset /path/to/sealed first.
This converter checks split and NPZ digests against the supplied manifest, but
does not replay upstream QA. Each selected [start,start+frames) becomes its
own independent clip. The resampled outputs do not inherit a quality seal.
Only WXYZ NPZ is supported. Do not pass the XYZW CSV. No pose repair, spatial
retargeting, collision filtering, or dynamics certification is performed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
FPS = 50


def joint_order(model):
    if (model.nq, model.nv, model.njnt) != (29, 28, 23) or model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected Q1 v3 with one free joint and 22 hinges")
    return [model.joint(i).name for i in range(1, 23)]


def load_raw(path, model):
    with np.load(path, allow_pickle=False) as z:
        if not {"q", "fps", "joint_names"} <= set(z.files):
            raise ValueError(f"{path}: need q, fps, joint_names")
        raw, rate, names = z["q"], z["fps"], z["joint_names"]
        if raw.ndim != 2 or raw.shape[1] != 29 or len(raw) < 2 or raw.dtype.kind != "f":
            raise ValueError(f"{path}: expected floating q[T,29], T >= 2")
        if rate.size != 1 or rate.dtype.kind not in "fiu":
            raise ValueError(f"{path}: fps must be a single number")
        hz = float(rate.item())
        if not np.isfinite(hz) or hz <= 0:
            raise ValueError(f"{path}: invalid fps")
        if names.shape != (22,) or names.dtype.kind not in ("S", "U"):
            raise ValueError(f"{path}: need 22 joint names as text")
        names = names.astype(str).tolist()
        order = joint_order(model)
        if len(set(names)) != 22 or set(names) != set(order):
            raise ValueError(
                f"{path}: duplicate, missing or unknown Q1 joint. "
                f"Missing {sorted(set(order) - set(names))}, extra {sorted(set(names) - set(order))}"
            )
        q = raw.astype(np.float64)
        q[:, 7:] = q[:, [7 + names.index(j) for j in order]]
    if not np.isfinite(q).all() or np.max(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1)) > 1e-4:
        raise ValueError(f"{path}: invalid pose or root quaternion")
    return q, hz, names


def resample(q, hz, model):
    """Linear xyz/joints; shortest-path quaternion SLERP; no duration padding."""
    if len(q) < 2:
        raise ValueError("Need at least two source poses")
    t = np.arange(len(q), dtype=np.float64) / hz
    n = 1 + int(np.floor(t[-1] * FPS + 1e-9))
    if n < 2:
        raise ValueError("Source interval is shorter than 20 ms")
    ts = np.minimum(np.arange(n) / FPS, t[-1])
    out = interp1d(t, q, axis=0)(ts)
    rots = Rotation.from_quat(q[:, [4, 5, 6, 3]])
    quat = Slerp(t, rots)(ts).as_quat()[:, [3, 0, 1, 2]]
    flips = (quat[:-1] * quat[1:]).sum(1) < 0
    quat[1:] *= np.cumprod(np.where(flips, -1.0, 1.0))[:, None]
    out[:, 3:7] = quat
    # mj_differentiatePos uses the free joint's tangent coordinates:
    # translational velocity in world, angular velocity in the base frame.
    slopes = np.empty((n - 1, 28))
    for i, d in enumerate(slopes):
        mj.mj_differentiatePos(model, d, 1 / FPS, out[i], out[i + 1])
    vel = np.empty((n, 28))
    vel[0], vel[-1] = slopes[0], slopes[-1]
    vel[1:-1] = 0.5 * (slopes[:-1] + slopes[1:])
    if not (np.isfinite(out).all() and np.isfinite(vel).all()):
        raise ValueError("Nonfinite resampling result")
    return out, vel


def save(out, name, q, hz, model):
    lo, hi = model.jnt_range[1:].T
    violation = np.maximum(lo - q[:, 7:], q[:, 7:] - hi)
    if violation.max() > 1e-5:
        frame, j = np.unravel_index(violation.argmax(), violation.shape)
        raise ValueError(
            f"{name}: {joint_order(model)[j]} exceeds local XML limit by "
            f"{violation[frame, j]:.6g} rad at source frame {frame} within this span"
        )
    poses, vel = resample(q, hz, model)
    target = out / (name + ".npz")
    with target.open("xb") as f:
        np.savez_compressed(f, q=poses, vel=vel, fps=FPS, joint_names=joint_order(model))
    warn = " (too short for default train.py 16+32+33 lookahead)" if len(poses) <= 81 else ""
    print(f"{target.name}: {len(q)} @ {hz:g} Hz -> {len(poses)} @ 50 Hz{warn}")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sealed_spans(dataset, split, model):
    root = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    seal = root.get("seal", {})
    index = dataset / f"walk_{split}" / "manifest.json"
    if (
        root.get("robot") != "q1"
        or root.get("npz_quaternion") != "wxyz"
        or seal.get("complete") is not True
        or seal["split_manifest_sha256"][split] != digest(index)
    ):
        raise ValueError("Expected a sealed Q1 dataset with WXYZ NPZ and intact split manifest")
    spec = json.loads(index.read_text(encoding="utf-8"))
    if (
        spec["split"] != split
        or spec["fps"] != root["fps"]
        or spec["joint_names"] != root["joint_names"]
    ):
        raise ValueError("Split metadata mismatch")
    records = {c["name"]: c for c in root["clips"]}
    if not spec["clips"] or len(records) != len(root["clips"]):
        raise ValueError("Empty split or duplicate source clip")
    cached = None
    for row in spec["clips"]:
        source, start, count = row["source_clip"], row["start"], row["frames"]
        if not source or Path(source).name != source or source in {".", ".."}:
            raise ValueError("Invalid source name")
        record = records[source]
        expected = "eval" if source in seal["heldout_source_clips"] else "train"
        if (
            expected != split
            or record["split"] != split
            or row["split"] != split
            or type(start) is not int
            or type(count) is not int
            or start < 0
            or count < 2
        ):
            raise ValueError(f"Unexpected source assignment or interval for {source}")
        if source != cached:
            path = dataset / "npz" / (source + ".npz")
            if (
                not path.resolve().is_relative_to(dataset.resolve())
                or digest(path) != record["npz_sha256"]
            ):
                raise ValueError(f"Invalid NPZ path or checksum: {source}")
            q, hz, names = load_raw(path, model)
            if hz != root["fps"] or names != root["joint_names"] or len(q) != record["frames"]:
                raise ValueError(f"NPZ metadata mismatch: {source}")
            cached = source
        if start + count > len(q):
            raise ValueError(f"Span outside source clip: {source}")
        yield f"{source}_{start:07d}_{start + count:07d}", q[start : start + count], hz


def self_test(model):
    """Check order, SLERP sign changes, angular frame, finite differences and raw/split routes."""
    names = joint_order(model)
    t = np.arange(121) / 30.0
    q = np.zeros((len(t), 29))
    q[:, 7:] = model.jnt_range[1:].mean(1)
    q[:, 7] += 0.01 * t
    q[:, 0], q[:, 2] = t * 0.7, 0.47
    R = Rotation.from_euler("x", 0.6) * Rotation.from_euler("z", t[:, None] * 0.55)
    q[:, 3:7] = R.as_quat()[:, [3, 0, 1, 2]]
    q[1::2, 3:7] *= -1
    shuffled = np.column_stack((q[:, :7], q[:, 7:][:, ::-1]))
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base / "npz").mkdir()
        src = base / "npz" / "example.npz"
        np.savez(src, q=shuffled, fps=30.0, joint_names=names[::-1])
        raw, hz, raw_names = load_raw(src, model)
        np.testing.assert_allclose(raw, q, atol=1e-12)
        save(base, "converted", raw, hz, model)
        with np.load(base / "converted.npz", allow_pickle=False) as z:
            assert z["q"].shape == (201, 29) and z["vel"].shape == (201, 28)
            np.testing.assert_array_equal(z["joint_names"], names)
            assert z["fps"].item() == 50
            expected = np.zeros_like(z["vel"])
            expected[:, [0, 5, 6]] = [0.7, 0.55, 0.01]
            np.testing.assert_allclose(z["vel"], expected, atol=1e-10)
            np.testing.assert_allclose(z["q"][:, 0], np.arange(201) * 0.014, atol=1e-12)
        broken = base / "invalid.npz"
        np.savez(broken, q=q, fps=30.0, joint_names=names[:-1] + [names[0]])
        try:
            load_raw(broken, model)
        except ValueError as e:
            assert "duplicate" in str(e)
        else:
            raise AssertionError("Duplicate name accepted")
        idx = base / "walk_train" / "manifest.json"
        idx.parent.mkdir()
        meta = dict(fps=30.0, joint_names=raw_names, robot="q1")
        spans = [dict(source_clip="example", split="train", start=s, frames=55) for s in (0, 66)]
        idx.write_text(json.dumps(dict(**meta, split="train", clips=spans)), encoding="utf-8")
        seal = dict(complete=True, heldout_source_clips=[], split_manifest_sha256={"train": digest(idx)})
        rec = dict(name="example", frames=len(raw), split="train", npz_sha256=digest(src))
        (base / "manifest.json").write_text(
            json.dumps(dict(**meta, seal=seal, clips=[rec], npz_quaternion="wxyz")), encoding="utf-8"
        )
        slices = list(sealed_spans(base, "train", model))
        assert len(slices) == 2
        for row, (_, piece, hz) in zip(spans, slices, strict=True):
            np.testing.assert_array_equal(piece, q[row["start"] : row["start"] + 55])
            assert resample(piece, hz, model)[0].shape == (91, 29)
    print(
        "PASS: shuffled names, duplicate rejection, 30->50 Hz, quaternion signs, local omega, split spans"
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("sources", nargs="*", type=Path, help="raw NPZ file(s) or flat NPZ directory")
    p.add_argument("--dataset", type=Path, help="sealed frax-q1 dataset root")
    p.add_argument("--split", choices=("train", "eval"))
    p.add_argument("--xml", type=Path, default=HERE / "q1.xml")
    p.add_argument("--out", type=Path, default=HERE / "data")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    model = mj.MjModel.from_xml_path(str(args.xml))
    if args.self_test:
        return self_test(model)
    if bool(args.dataset) == bool(args.sources) or bool(args.dataset) != bool(args.split):
        p.error("Choose raw sources OR --dataset DIR --split train|eval")
    if args.dataset and args.out.resolve().is_relative_to(args.dataset.resolve()):
        p.error("Keep outputs outside the sealed dataset")
    if args.out.exists() and any(args.out.glob("*.npz")):
        p.error("Use separate empty output folders for train, eval and raw imports")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dataset:
        for name, q, hz in sealed_spans(args.dataset, args.split, model):
            save(args.out, name, q, hz, model)
    else:
        paths = [f for s in args.sources for f in (sorted(s.glob("*.npz")) if s.is_dir() else [s])]
        if (
            not paths
            or any(f.suffix != ".npz" for f in paths)
            or len(set(f.stem for f in paths)) != len(paths)
        ):
            p.error("Need NPZ files with distinct basenames")
        print("Raw import: no upstream quality filtering or train/eval separation.")
        for f in paths:
            q, hz, _ = load_raw(f, model)
            save(args.out, f.stem, q, hz, model)


if __name__ == "__main__":
    main()
