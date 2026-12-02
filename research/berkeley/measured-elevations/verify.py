"""Test the final binary meshes in both frames, probing each opening and paired solid controls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from stage import OPENINGS, SCALE, metric

from worldblox.export import write_json


def covered(mesh, x, y):
    # A normal ray through a Y-up opening intersects any triangle whose projection spans the query point.
    a, b, c = mesh.triangles[:, :, :2].transpose(1, 0, 2)
    ab, ac, right = b - a, c - a, np.array([x, y]) - a
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    good = abs(det) > 1e-12
    s = (right[good, 0] * ac[good, 1] - right[good, 1] * ac[good, 0]) / det[good]
    t = (ab[good, 0] * right[good, 1] - ab[good, 1] * right[good, 0]) / det[good]
    return bool(np.any((s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)))


def verify(folder):
    receipt = json.loads((folder / "greek-stage-registered.json").read_bytes())
    T = np.array(receipt["asset"]["local_to_world_m"])
    assert abs(np.linalg.det(T[:3, :3]) - 1) < 1e-12
    local, registered = [
        trimesh.load(
            folder / ("greek-stage-" + k + ".glb"), force="scene", process=False
        )
        for k in ("local", "registered")
    ]
    assert (
        local.metadata["sources"]
        == registered.metadata["sources"]
        == receipt["sources"]
        and local.metadata["units"] == "metres"
    )
    assert local.geometry.keys() == registered.geometry.keys()
    max_error = 0
    for name, m in local.geometry.items():
        other = registered.geometry[name]
        assert m.is_winding_consistent and other.is_watertight
        assert np.array_equal(m.faces, other.faces)
        transformed = trimesh.transform_points(m.vertices, T)
        max_error = max(
            max_error, np.max(np.linalg.norm(transformed - other.vertices, axis=1))
        )
    assert max_error < 0.0002
    mesh = trimesh.util.concatenate(list(local.geometry.values()))
    check = []
    for rect in OPENINGS:
        left, top, right, bottom = rect
        h = bottom - top
        w = right - left
        inside = [
            metric(left + a * w, top + b * h)
            for a, b in [
                (0.5, 0.5),
                (0.15, 0.15),
                (0.15, 0.85),
                (0.85, 0.15),
                (0.85, 0.85),
            ]
        ]
        walls = [
            metric(left - 8, top + 0.55 * h),
            metric(right + 8, top + 0.55 * h),
            metric((left + right) / 2, top - 8),
        ]
        assert not any(covered(mesh, *p) for p in inside) and all(
            covered(mesh, *p) for p in walls
        )
        check.append(
            {
                "opening_width_m": w * SCALE,
                "opening_height_m": h * SCALE,
                "rays_through_void": len(inside),
                "adjacent_solid_hits": len(walls),
            }
        )
    return {
        "mesh_transform_max_vertex_error_m": max_error,
        "positive_unit_rotation_determinant": np.linalg.det(T[:3, :3]),
        "tested_openings": check,
        "source_metadata_in_both_glbs": True,
        "glb_sha256": {
            k: hashlib.sha256(
                (folder / ("greek-stage-" + k + ".glb")).read_bytes()
            ).hexdigest()
            for k in ("local", "registered")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    write_json(args.folder / "mesh-checks.json", verify(args.folder))
