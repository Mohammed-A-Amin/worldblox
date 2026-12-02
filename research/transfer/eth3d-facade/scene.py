"""Bind existing whole-frame ETH3D methods to the independent facade scene in this process."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / "eth3d-openings"
SOURCE = Path("build/eth3d-facade/facade")
BUILD = SOURCE.parent
CALIBRATION = SOURCE / "dslr_calibration_undistorted"
IMAGES = SOURCE / "images/dslr_images_undistorted"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def select_groups():
    import numpy as np
    from scipy.spatial.transform import Rotation

    poses = {}
    with (CALIBRATION / "images.txt").open() as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            data = line.split()
            next(f)
            q = np.array(data[1:5], dtype=float)
            rot = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            poses[Path(data[-1]).name] = (
                -rot.T @ np.array(data[5:8], dtype=float),
                rot[2],
            )
    names = sorted(poses)
    anchors = [names[round(f * (len(names) - 1))] for f in (1 / 3, 2 / 3)]
    used = set(anchors)
    for group, anchor in zip(("a", "b"), anchors, strict=True):
        origin, forward = poses[anchor]
        candidates = []
        for name in names:
            if name in used:
                continue
            center, axis = poses[name]
            distance = np.linalg.norm(origin - center)
            angle = np.rad2deg(np.arccos(np.clip(forward @ axis, -1, 1)))
            preferred = 0.5 <= distance <= 8.0 and angle <= 35
            candidates.append(
                (not preferred, abs(distance - 2) + 0.04 * angle, name, distance, angle)
            )
        chosen = sorted(candidates)[:3]
        used.update(row[2] for row in chosen)
        split = {
            "construction": [anchor, chosen[0][2], chosen[1][2]],
            "evaluation_image": chosen[2][2],
            "candidate_camera_count": len(names),
            "selection": [
                {
                    "image": n,
                    "fallback": bool(f),
                    "cost": c,
                    "distance_m": d,
                    "angle_degrees": a,
                }
                for f, c, n, d, a in chosen
            ],
            "calibration_image_metadata_sha256": sha(CALIBRATION / "images.txt"),
            "protocol_sha256": sha(HERE / "PROTOCOL.md"),
        }
        write(HERE / f"{group}-split.json", split)
        print(group, split["construction"], split["evaluation_image"], flush=True)


def bind_geometry():
    sys.path.insert(0, str(UPSTREAM))
    import fit
    import plane_sweep

    fit.DATA = plane_sweep.DATA = SOURCE
    fit.CAL = CALIBRATION
    return fit, plane_sweep


if __name__ == "__main__":
    select_groups()
