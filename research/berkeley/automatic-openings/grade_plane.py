"""Compare full-image and sliced two-photo metric opening profiles against an independent camera."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point, Polygon

from scripts.grade_south_hall import camera

BASE = Path("worldblox/data/facades/w24024509-observations.json")
REFERENCE = Path("research/berkeley/south-hall/heldout-2018.json")


def profile_grade(profiles, ref):
    origin = np.asarray(ref["facade_origin_east_up_south_m"])
    intrinsics, pose, control_errors = camera(ref, origin)
    x, z = ref["axis_east_south"]
    projected = []
    for p in profiles:
        station, height = np.asarray(p.exterior.coords).T
        world = np.column_stack([station * x, height, station * z])
        cam = (world - pose[:3, 3]) @ pose[:3, :3]
        if not np.all(cam[:, 2] > 0):
            raise ValueError("Projected profile behind camera")
        uv = cam @ intrinsics.T
        projected.append(Polygon(uv[:, :2] / uv[:, 2:]).buffer(0))
    scored = {}
    for k in ("facade_window_glass_px", "dormer_glass_px", "solid_wall_or_roof_px"):
        scored[k] = {
            "covered": sum(
                any(p.covers(Point(pt)) for p in projected) for pt in ref[k]
            ),
            "points": len(ref[k]),
        }
    return {
        "profiles": len(profiles),
        "reference_control_p90_px": float(np.quantile(control_errors, 0.9)),
        "screened_pixels": scored,
    }


def compare(candidate):
    ref = json.loads(REFERENCE.read_bytes())
    rows = {}
    inputs = {}
    for key, path in (("original", BASE), ("sliced", candidate)):
        data = json.loads(path.read_bytes())
        inputs[key] = [
            Polygon(o["profile_m"]) for o in data["openings"] if "window" in o["label"]
        ]
        rows[key] = profile_grade(inputs[key], ref)
    overlap = np.array(
        [
            [a.intersection(b).area / a.union(b).area for b in inputs["sliced"]]
            for a in inputs["original"]
        ]
    )
    old, new = linear_sum_assignment(-overlap)
    paired = [(a, b) for a, b in zip(old, new) if overlap[a, b] >= 0.50]
    rows["matched_metric_profiles_at_iou_0_5"] = len(paired)
    if paired:
        rows["median_paired_iou"] = float(np.median([overlap[a, b] for a, b in paired]))
        rows["median_profile_center_shift_m"] = float(
            np.median(
                [
                    inputs["original"][a].centroid.distance(
                        inputs["sliced"][b].centroid
                    )
                    for a, b in paired
                ]
            )
        )
    rows["source_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (BASE, candidate, REFERENCE)
    }
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sliced", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(compare(args.sliced), sort_keys=True, indent=2) + "\n"
    )
