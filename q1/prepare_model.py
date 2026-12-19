"""Prepare the Q1 V3 contact approximation locally from a pinned upstream MJCF.

Original repository PrimebotTech/primebot-q1-urdf now redirects to QyroTech.
No meshes are required. The original collision meshes are NOT reproduced:
the two feet use five spheres each and the head has no collision geometry.
Use the source under its upstream terms. This tool does not redistribute it.
"""

import argparse
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REPO = "QyroTech/qyro-q1-urdf"
REV = "9657817ba375f41b0e5d2b62d8d6b72b757cdf4f"
SOURCE = f"https://raw.githubusercontent.com/{REPO}/{REV}/xml/q1_v3.xml"
SOURCE_SHA256 = "f427baa7c37905358ad86499a3df654c7676eec5658c2d3da356863bcde571cc"
MODEL_SHA256 = "4dbedd98663a2e044492721d70a5b460e4c1a0978cb9fb4bd4509189298176cf"
OUT = Path(__file__).resolve().with_name("q1.xml")


def verify(data, digest, label):
    actual = sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"{label} SHA-256 mismatch: {actual}, expected {digest}")


def prepare(source):
    verify(source, SOURCE_SHA256, "q1_v3.xml")
    root = ET.fromstring(source)
    collision_meshes = []
    for parent in root.iter():
        for elt in list(parent):
            if elt.tag == "mesh":
                parent.remove(elt)
            elif elt.tag == "geom" and elt.get("type") == "mesh":
                if (elt.get("contype"), elt.get("conaffinity")) != ("0", "0"):
                    collision_meshes.append(elt.get("mesh"))
                parent.remove(elt)
    feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
    if sorted(collision_meshes) != sorted(feet + ["head_link"]):
        raise ValueError(f"Unexpected collision meshes: {collision_meshes}")
    # Four flat-sole contacts and one raised toe contact, in ankle frames (m).
    points = [(x, y, -0.0391) for x in (-0.05, 0.095) for y in (0.023, -0.023)]
    points.append((0.12, 0.0, -0.035))
    for name in feet:
        ankle = root.find(f".//body[@name='{name}']")
        for i, point in enumerate(points):
            ET.SubElement(
                ankle,
                "geom",
                name=f"{name}_foot_{i}",
                type="sphere",
                size=".002",
                pos=" ".join(map(str, point)),
            )
    result = ET.tostring(root, encoding="utf-8")
    verify(result, MODEL_SHA256, "converted model")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="local copy of upstream xml/q1_v3.xml")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    path = args.out
    if path.exists():
        verify(path.read_bytes(), MODEL_SHA256, str(path))
        print(f"Already prepared, verified {path} ({MODEL_SHA256})")
        return
    if args.source:
        data = args.source.read_bytes()
        # Accept Windows Git checkouts only when normalized bytes match the pin.
        if sha256(data).hexdigest() != SOURCE_SHA256:
            data = data.replace(b"\r\n", b"\n")
    else:
        print(f"Downloading {SOURCE}")
        with urlopen(SOURCE, timeout=30) as response:
            data = response.read(1_000_000)
    result = prepare(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(result)
    print(f"Source {SOURCE} (sha256 {SOURCE_SHA256})")
    print(f"Prepared {path} (sha256 {MODEL_SHA256})")


if __name__ == "__main__":
    main()
