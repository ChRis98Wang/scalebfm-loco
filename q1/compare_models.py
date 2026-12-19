"""Compare the two named Q1 MJCF revisions, without loading external meshes.
    python compare_models.py /path/to/q1_contact_v2.xml
All deltas are external minus local unless specified otherwise.
"""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
URL = (
    "https://github.com/SherlockNolan/ScaleBFM_Plus/blob/"
    "857dbc6ef2263c89b6bf60f9368aeac15b086ecc/assets/robots/q1/q1_contact_v2.xml"
)
HASH = "04e9199665a4b9196603b817e5048fa5eb5f7f861f0510cbd677b3f3e7625236"
LOCAL = "4dbedd98663a2e044492721d70a5b460e4c1a0978cb9fb4bd4509189298176cf"


def vec(e, key, default=None):
    return np.array([float(x) for x in e.get(key, default).split()])


def rot(e):
    if any(key in e.attrib for key in ("euler", "axisangle", "xyaxes", "zaxis")):
        raise ValueError("Only MJCF quaternion rotations are supported here")
    return Rotation.from_quat(np.roll(vec(e, "quat", "1 0 0 0"), -1)).as_matrix()


def load(path, known_hash, origin):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    root = ET.fromstring(raw)
    if root.find("compiler").get("angle") != "radian" or root.find(".//include") is not None:
        raise ValueError("Expected standalone MJCF with angles in radians")
    bodies = {b.get("name"): b for b in root.findall("./worldbody//body")}
    hinges = {j.get("name"): j for j in root.findall("./worldbody//joint")}
    if len(hinges) != 22 or not all(j.get("type", "hinge") == "hinge" for j in hinges.values()):
        raise ValueError("Expected Q1 with 22 hinge joints")
    masses = {}
    for name, b in bodies.items():
        inertial = b.find("inertial")
        if inertial is None:
            if b.findall("geom"):
                raise ValueError("Implicit inertia is not supported")
            masses[name] = (0.0, np.zeros(3), np.zeros((3, 3)))
        else:
            R = rot(inertial)
            inertia = R @ np.diag(vec(inertial, "diaginertia")) @ R.T
            masses[name] = (float(inertial.get("mass")), vec(inertial, "pos"), inertia)
    meta = dict(
        model=root.get("model"),
        sha256=digest,
        source=origin if digest == known_hash else "Unrecognized XML revision, supplied by caller",
        matches_known_revision=digest == known_hash,
        total_mass_kg=round(sum(v[0] for v in masses.values()), 9),
        motor_count=len(root.findall("./actuator/motor")),
    )
    return meta, hinges, masses, bodies


def endpoint(body_map, side, suffix):
    elbow = body_map[side + "_elbow_link"]
    b = elbow.find("./body[@name='%s']" % (side + suffix))
    if b is None or b.find("joint") is not None or b.find("freejoint") is not None:
        raise ValueError("Expected a fixed endpoint directly under the elbow")
    return b.get("name"), vec(b, "pos"), rot(b)


def run(local, other):
    a, j1, m1, b1 = load(local, LOCAL, "Q1 v3, collision proxy (prepare_model.py)")
    b, j2, m2, b2 = load(other, HASH, URL)
    if set(j1) != set(j2):
        raise ValueError("Models have different joint names")
    rows = {}
    for name, left in j1.items():
        right = j2[name]
        lo, hi = (vec(j, "range") for j in (left, right))
        rows[name] = dict(
            local_rad=lo.tolist(),
            external_rad=hi.tolist(),
            delta_rad=(hi - lo).round(9).tolist(),
            local_subset=bool(hi[0] <= lo[0] and lo[1] <= hi[1]),
            same_axis_in_link=bool(np.array_equal(vec(left, "axis"), vec(right, "axis"))),
            xml_actuator_limits_Nm=[vec(j, "actuatorfrcrange").tolist() for j in (left, right)],
            xml_armature_kg_m2=[float(j.get("armature", 0)) for j in (left, right)],
            xml_damping_Nm_s_rad=[float(j.get("damping", 0)) for j in (left, right)],
        )
    bodies = {}
    for name in sorted(set(m1) | set(m2)):
        u, v = m1.get(name), m2.get(name)
        row = dict(local_kg=u[0] if u else None, external_kg=v[0] if v else None)
        if u and v:
            row.update(
                delta_kg=round(v[0] - u[0], 9),
                delta_com_mm=((v[1] - u[1]) * 1000).round(7).tolist(),
                delta_I_fro_kg_m2=round(float(np.linalg.norm(v[2] - u[2])), 12),
            )
        bodies[name] = row
    points = {}
    for side in ("left", "right"):
        n1, p1, R1 = endpoint(b1, side, "_wrist_yaw_link")
        n2, p2, R2 = endpoint(b2, side, "_hand_mocap")
        # T_mocap_to_wrist = inv(T_elbow_mocap) @ T_elbow_wrist
        relative = R2.T @ R1
        points[side] = dict(
            local=n1,
            external=n2,
            local_elbow_xyz_m=p1.tolist(),
            external_elbow_xyz_m=p2.tolist(),
            delta_elbow_mm=((p2 - p1) * 1000).round(7).tolist(),
            distance_mm=round(float(np.linalg.norm(p2 - p1) * 1000), 7),
            angle_deg=round(float(np.rad2deg(Rotation.from_matrix(relative).magnitude())), 8),
            wrist_origin_in_mocap_m=(R2.T @ (p1 - p2)).round(12).tolist(),
            wrist_rotation_in_mocap=relative.round(12).tolist(),
        )
    summary = dict(
        same_hinge_order=list(j1) == list(j2),
        same_local_joint_axes=all(r["same_axis_in_link"] for r in rows.values()),
        range_mismatch_count=sum(r["local_rad"] != r["external_rad"] for r in rows.values()),
        local_subset_count=sum(r["local_subset"] for r in rows.values()),
        largest_abs_bound_change_rad=max(abs(x) for r in rows.values() for x in r["delta_rad"]),
        total_mass_delta_kg=round(b["total_mass_kg"] - a["total_mass_kg"], 9),
        matched_links=sum(r.get("delta_kg") is not None for r in bodies.values()),
        matched_links_with_changed_inertia=sum(
            r.get("delta_I_fro_kg_m2", 0) > 0 for r in bodies.values()
        ),
    )
    return dict(
        local=a,
        external=b,
        summary=summary,
        notes=[
            "External minus local. Paired arrays are ordered [local, external]. Ranges use [min, max] in radians.",
            "XML only. Runtime overrides (e.g. PD, reflected inertia and torque clamps in sim.py) are excluded.",
            "Explicit rigid-body masses include fixed children. No armature is added to mass.",
            "Inertia is compared at each link COM, expressed in its own body axes via R diag(I) R^T. "
            "delta_I_fro is the Frobenius norm of the difference. Only same-name links are compared.",
            "Offsets assume aligned left or right elbow frames. The two endpoints encode different anatomical points. "
            "Distance is not a measured tracking error. Inertial rotations do not rotate the body frame.",
            "Given the external endpoint world pose (p,R), the local wrist pose is "
            "(p + R @ wrist_origin_in_mocap_m, R @ wrist_rotation_in_mocap).",
        ],
        fixed_points=points,
        joints=rows,
        bodies=bodies,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("external", type=Path)
    ap.add_argument("--local", type=Path, default=HERE / "q1.xml")
    ap.add_argument("--out", type=Path, default=HERE / "model_comparison.json")
    args = ap.parse_args()
    result = run(args.local, args.external)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("local", "external", "summary", "fixed_points")}, indent=2))
