"""Measure packed walking surfaces against the surveyed Stephens north sill."""
import json
from hashlib import file_digest
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "52"))
from native import HOST, ORIGIN, decode, local
from audit_native_walls import read_manifest
from benchmark_native import once

BUILD = HERE.parents[1] / "ground-photo-campus-v11-verified"
SILL = 101.18


def check():
    place = once(BUILD)
    if not np.allclose(read_manifest(BUILD)["assembled_origin_east_up_south_m"], ORIGIN):
        raise ValueError("Stephens survey and v11 use different assembly origins")
    metadata = json.loads(place.with_name("conversion.json").read_text())
    nodes = {mesh["node"] for mesh in metadata["meshes"]
             if mesh["walkable"] and mesh["node"][:7] in {"r02_c05", "r03_c05"}}
    all_triangles = decode(place, lambda node: node in nodes or node == "Collision-" + HOST)
    if "Collision-" + HOST not in all_triangles:
        raise ValueError("The original Stephens building collision is missing")
    x, depth = np.meshgrid(np.arange(-8, 8.01, .25), np.arange(-8, -.20, .25))
    probes = np.column_stack((x.ravel(), depth.ravel()))
    heights = np.full(len(probes), -np.inf)
    for node in sorted(nodes):
        for tri in local(all_triangles[node]):
            plan = tri[:, [0, 2]]
            low, high = plan.min(axis=0), plan.max(axis=0)
            overlap = np.flatnonzero(((probes >= low - 1e-6) & (probes <= high + 1e-6)).all(axis=1))
            if not len(overlap):
                continue
            axes = (plan[1:] - plan[0]).T
            if abs(np.linalg.det(axes)) < 1e-9:
                continue
            weights = np.linalg.solve(axes, (probes[overlap] - plan[0]).T).T
            inside = (weights >= -1e-6).all(axis=1) & (weights.sum(axis=1) <= 1 + 1e-6)
            projected = tri[0, 1] + weights[inside] @ (tri[1:, 1] - tri[0, 1])
            valid = projected <= SILL + .23
            ids = overlap[inside][valid]
            heights[ids] = np.maximum(heights[ids], projected[valid])
    mouth = (abs(probes[:, 0] - .32) < 2.25) & (probes[:, 1] >= -4.25)
    with place.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {
        "place_sha256": digest,
        "probe_count": len(probes),
        "immediate_mouth_probe_count": int(mouth.sum()),
        "immediate_mouth_finite_count": int(np.isfinite(heights[mouth]).sum()),
        "support_within_0_23_m_of_sill_count": int((abs(heights - SILL) <= .23).sum()),
        "immediate_mouth_top_navd88_m": float(heights[mouth].max()),
        "immediate_mouth_gap_m": float(SILL - heights[mouth].max()),
        "survey_sill_navd88_m": SILL,
        "original_collision_node": "Collision-" + HOST,
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
