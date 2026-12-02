"""Compare two fixed terrain spacings against independent raw ground returns in Berkeley."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import laspy
import numpy as np
from scipy.ndimage import binary_erosion

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.survey import GEODETIC_RADIUS, HALO, REFERENCE, _fingerprint, prepare_survey
from worldblox.terrain import TerrainFaces


def stable_cells(survey):
    """Use the 1 m exposed, low-slope registration screen already used in survey.py."""
    new, old = survey._observed_ground, survey._reference_ground
    dz, dx = np.gradient(new)
    return (
        (np.hypot(dx, dz) < 0.15)
        & (survey._surface - new < 0.35)
        & (survey._reference_surface - old < 0.35)
        & binary_erosion(np.isfinite(new) & np.isfinite(old))
    )


def ground_returns(cache, grid, stable):
    base = cache / "survey"
    record = base / "derived" / _fingerprint(grid) / REFERENCE / "source.json"
    digests = json.loads(record.read_text())["raw_sha256"]
    rows = []
    node_count = 0
    for rel, digest in sorted(digests.items()):
        if not rel.endswith(".laz"):
            continue
        raw = (base / "raw" / REFERENCE / rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected reference scan content at {rel}")
        node_count += 1
        cloud = laspy.read(io.BytesIO(raw))
        keep = (np.asarray(cloud.classification) == 2) & ~np.asarray(cloud.withheld, bool)
        mx, my = np.asarray(cloud.x)[keep], np.asarray(cloud.y)[keep]
        x, z = grid.project(
            np.degrees(mx / GEODETIC_RADIUS),
            np.degrees(np.arctan(np.sinh(my / GEODETIC_RADIUS))),
        )
        inside = (x >= 0) & (x < grid.width) & (z >= 0) & (z < grid.height)
        x, z = x[inside], z[inside]
        height = np.asarray(cloud.z)[keep][inside]
        col, row = (x + HALO).astype(int), (z + HALO).astype(int)
        visible = stable[row, col]
        if visible.any():
            cell_id = row * stable.shape[1] + col
            rows.append(np.column_stack((x, z, height, cell_id))[visible])
    if not rows:
        raise ValueError("No raw returns pass the terrain registration screen")
    return np.concatenate(rows), node_count


def dense_posts(tile, survey):
    left, north, right, south = tile.bounds
    nx = int(np.ceil((right - left) / 2.24)) + 1
    nz = int(np.ceil((south - north) / 2.24)) + 1
    x, z = np.meshgrid(np.linspace(left, right, nx), np.linspace(north, south, nz))
    return survey.ground(x, z).astype(np.float32)


def statistics(errors):
    return {
        "median_absolute_m": float(np.median(np.abs(errors))),
        "p90_absolute_m": float(np.percentile(np.abs(errors), 90)),
        "median_signed_mesh_minus_older_m": float(np.median(errors)),
    }


def compare(build, cache):
    manifest = json.loads((build / "manifest.json").read_text())
    grid = Grid()
    if tuple(manifest["bounds_wsen"]) != grid.bounds or manifest["tile_size_m"] != grid.tile_size:
        raise ValueError("The benchmark expects the Berkeley grid and its original tile size")
    survey = prepare_survey(grid, cache)
    points, nodes = ground_returns(cache, grid, stable_cells(survey))
    tile_id = (points[:, 1] // grid.tile_size).astype(int) * grid.cols + (
        points[:, 0] // grid.tile_size
    ).astype(int)
    labels = ("released_4.48", "candidate_2.24")
    residuals = {label: np.empty(len(points)) for label in labels}
    costs = {label: Counter() for label in labels}
    tile_counts, improved = [], 0
    for tile in grid.tiles():
        inside = tile_id == tile.row * grid.cols + tile.col
        sample = points[inside]
        tile_counts.append(len(sample))
        existing = np.load(build / "terrain" / (tile.key + ".npy"), allow_pickle=False)
        tile_p90 = []
        for label, heights in zip(labels, (existing, dense_posts(tile, survey))):
            nz, nx = heights.shape
            top = 2 * (nx - 1) * (nz - 1)
            total = 2 * top + 4 * (nx + nz - 2)
            costs[label]["top_faces"] += top
            costs[label]["all_faces_including_bottom_and_sides"] += total
            costs[label]["max_closed_faces_per_tile"] = max(
                total, costs[label]["max_closed_faces_per_tile"]
            )
            if len(sample):
                delta = TerrainFaces(tile.bounds, heights).height(sample[:, :2]) - sample[:, 2]
                residuals[label][inside] = delta
                tile_p90.append(np.percentile(np.abs(delta), 90))
        if tile_p90:
            improved += int(tile_p90[1] < tile_p90[0])

    cells, index = np.unique(points[:, 3].astype(int), return_inverse=True)
    visits = np.bincount(index)
    results = {}
    for label, errors in residuals.items():
        cell_means = np.bincount(index, weights=errors) / visits
        results[label] = {
            **costs[label],
            "raw_point_weighted": statistics(errors),
            "equal_area_1m_cell_mean_residual": statistics(cell_means),
        }

    primary = survey.provenance["primary_lidar"]
    earlier = survey.provenance["evaluation_only_lidar"]
    return {
        "region": grid.bounds,
        "baseline_build": build.name,
        "baseline_assembly_sha256": manifest["assembly_sha256"],
        "primary_scan": primary["dataset"],
        "primary_source_manifest_sha256": primary["snapshot_manifest_sha256"],
        "heldout_scan": earlier["dataset"],
        "heldout_source_manifest_sha256": earlier["snapshot_manifest_sha256"],
        "raw_LAZ_nodes_sha256_verified": nodes,
        "reference_role": "Raw older-flight LAS class 2 at true XY. Excludes withheld and applies the pre-existing paired, exposed, low-slope 1 m cell screen. No vertical offset is fitted.",
        "mesh_generation": "Released posts and new 2.24 m posts sampled from the identical 2021 ground interpolator. Both use the exporter's piecewise triangle interpolation.",
        "raw_reference_points": len(points),
        "sampled_1m_cells": len(cells),
        "tiles_with_test_points": sum(n > 0 for n in tile_counts),
        "all_tiles": len(tile_counts),
        "min_max_reference_points_per_tile": [min(tile_counts), max(tile_counts)],
        "raw_p90_improved_tiles": improved,
        "cost_and_error": results,
        "limits": "This screen covers exposed, low-slope ground. Road curbs, steep ground, hidden terrain, player-level appearance and game performance require separate tests.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build/berkeley-walking-scale"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/worldblox"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.build, args.cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
