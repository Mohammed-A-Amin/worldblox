"""Select one previously frozen photo-only wall, independent of scanner content."""

import sys
from pathlib import Path

import numpy as np
import pycolmap

HERE = Path(__file__).resolve().parent
OUT = Path("build/giannini-stereo-transfer")
F32 = HERE.parent / "eth3d-facade"
DATA = Path("build/eth3d-facade/facade")
CAL = DATA / "dslr_calibration_undistorted"
W09 = HERE.parents[1] / "berkeley/giannini-depth"
sys.path.insert(0, str(W09))
import construct as photometric

w06 = photometric.w06


def main():
    proposal = F32 / "a-sparse.json"
    first = min(w06.read(proposal)["openings"], key=lambda o: o["source_index"])
    rec = pycolmap.Reconstruction(CAL)
    all_images = {Path(im.name).name: im for im in rec.images.values()}
    anchor = w06.read(F32 / "a-split.json")["construction"][0]
    held_names = [
        w06.read(F32 / (k + "-split.json"))["evaluation_image"] for k in ["a", "b"]
    ]
    names = sorted(set(all_images) - set(held_names))
    selected = [
        names[i] for i in np.rint(np.linspace(0, len(names) - 1, 29)).astype(int)
    ]
    center = np.mean(first["corners_m"], axis=0)
    normal = w06.unit(np.asarray(first["plane_normal"]))
    if normal @ (all_images[anchor].projection_center() - center) < 0:
        normal = -normal
    up = w06.unit(np.array([0.0, 0.0, 1.0]) - normal * normal[2])
    right = np.cross(up, normal)
    origin = center + 3.9 * up
    row = {
        "source_index": first["source_index"],
        "source_basename": proposal.name,
        "source_sha256": w06.digest(proposal),
        "point_origin": origin.tolist(),
        "local_axes": np.stack((right, up, normal)).tolist(),
        "local_x_m": [-6.0, 6.0],
        "local_y_m": [-7.9, 0.1],
        "local_z_m": [-3.0, 3.0],
        "positive_depth": "toward F32 physical construction camera",
        "local_from_source": "(xyz - point_origin) @ local_axes.T",
        "source_to_glb": ["x", "z", "-y"],
        "protocol_sha256": w06.digest(HERE / "PLAN.md"),
        "f32_held_names": held_names,
        "camera_candidates": selected,
        "guard_camera_names": names,
        "calibration_sha256": {
            p.name: w06.digest(p) for p in sorted(CAL.glob("*.txt"))
        },
        "W09_compat": {
            "span_m": 12.0,
            "pavement_m": -8.05,
            "world_origin": [0.0, 0.0, 0.0],
            "metric_scale": 1.0,
        },
    }
    w06.write(HERE / "frame.json", row)
    print(
        "Frame", row["source_index"], row["point_origin"], row["local_axes"], flush=True
    )


if __name__ == "__main__":
    main()
