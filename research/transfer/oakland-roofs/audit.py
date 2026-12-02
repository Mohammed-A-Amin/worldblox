"""Verify lidar acquisition and the saved native solids, independently of selector scores."""

import argparse
import subprocess
from collections import Counter
from pathlib import Path

import laspy
import numpy as np
import trimesh
from replay import PRIMARY, REFERENCE, digest, read, verified, verify_scan

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.survey import GEODETIC_RADIUS, _fingerprint


def acquisition(grid, cache, dataset, expected):
    raw = cache / "raw" / dataset
    stats = read(cache / "derived" / _fingerprint(grid) / dataset / "source.json")
    verify_scan(stats, expected)
    returns, times, digests = 0, [], set()
    for key, sha in stats["raw_sha256"].items():
        path = verified(raw / key, sha)
        if not key.endswith(".laz"):
            continue
        cloud = laspy.read(path, laz_backend=laspy.LazBackend.Lazrs)
        digests.add(sha)
        lon = np.degrees(cloud.x / GEODETIC_RADIUS)
        lat = np.degrees(np.arctan(np.sinh(cloud.y / GEODETIC_RADIUS)))
        x, z = grid.project(lon, lat)
        live = (
            (x >= 0)
            & (x < grid.width)
            & (z >= 0)
            & (z < grid.height)
            & ~np.asarray(cloud.withheld, dtype=bool)
        )
        stamps = np.asarray(cloud.gps_time)[live]
        if len(stamps):
            if not np.isfinite(stamps).all():
                raise ValueError(f"Nonfinite timestamp in {key}")
            times.append((float(stamps.min()), float(stamps.max())))
            returns += len(stamps)
    return digests, {
        "dataset": dataset,
        "snapshot_manifest_sha256": expected["snapshot_manifest_sha256"],
        "source_laz_count": len(digests),
        "non_withheld_points_inside_grid": returns,
        "recorded_point_gps_time_range_raw": [
            min(t[0] for t in times),
            max(t[1] for t in times),
        ],
    }


def audit(folder, cache, validator):
    frozen = read(folder / "frozen.json")
    grid = Grid((-122.2510, 37.80565, -122.24815, 37.80715))
    a, construction = acquisition(
        grid, cache, PRIMARY, frozen["source_snapshots"]["primary_lidar"]
    )
    b, reference = acquisition(
        grid, cache, REFERENCE, frozen["source_snapshots"]["evaluation_only_lidar"]
    )
    if (
        a & b
        or not construction["recorded_point_gps_time_range_raw"][0]
        > reference["recorded_point_gps_time_range_raw"][1]
    ):
        raise ValueError("Survey files or in-grid acquisition ranges overlap")
    models = {r["id"]: r["native"] for r in frozen["records"]}
    write_json(folder / "run.json", {"features": models})
    external = Path(__file__).resolve().parents[2] / "berkeley/roofer/validate.cjs"
    subprocess.run(
        ["node", str(external), str(folder), str(validator.resolve())], check=True
    )
    validations = read(folder / "validation.json")
    solids = {}
    for ident, check in sorted(validations.items()):
        data = models[ident]
        file = verified(folder / "models" / (ident + ".glb"), data["sha256"])
        mesh = trimesh.load(file, force="mesh", process=False)
        minimum = float(np.min(mesh.area_faces))
        closed = bool(mesh.is_volume and mesh.is_winding_consistent)
        if (
            minimum <= 0
            or not closed
            or len(mesh.faces) != data["triangles"]
            or not np.isfinite(mesh.vertices).all()
        ):
            raise ValueError(f"Invalid triangulation of {ident}")
        solids[ident] = {
            "triangles": len(mesh.faces),
            "closed_positive_volume": closed,
            "minimum_face_area_m2": minimum,
            **check,
        }
    return {
        "decision_sha256": digest(folder / "frozen.json"),
        "protocol_sha256": frozen["protocol_sha256"],
        "native_states": dict(Counter(c["status"] for c in models.values())),
        "construction": construction,
        "reference": reference,
        "shared_raw_laz_hashes": len(a & b),
        "in_grid_raw_gps_time_ranges_disjoint": True,
        "validator": read(validator / "package.json")["version"],
        "verified_models": solids,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path(".cache/worldblox/survey"))
    p.add_argument(
        "--validator",
        type=Path,
        default=Path("/tmp/worldblox-tools/node_modules/gltf-validator"),
    )
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    write_json(a.report, audit(a.folder, a.cache, a.validator))
