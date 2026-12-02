"""W10 scanner-only site selection, followed by evaluation of the sealed photo meshes."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
OUT = Path("build/giannini-stereo-transfer")
DATA = Path("build/eth3d-facade/facade/dslr_scan_eval")
sys.path.insert(0, str(HERE.parent / "facade-view-coverage"))
from grade_free_space import BeamCells, intersections
from grade_relief import changes, digest, intersect, metrics
from relief import grid
from survey import station_data

# A row vector in glTF (x,z,-y) is multiplied by this matrix to recover source XYZ.
GLB_TO_SOURCE = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
STEP = 0.04
METHODS = ("flat", "sparse", "guarded", "stereo", "support-flat")


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def patch_frame():
    frame = read(HERE / "frame.json")
    assert frame["source_to_glb"] == ["x", "z", "-y"]
    assert frame["positive_depth"] == "toward F32 physical construction camera"
    basis = np.asarray(frame["local_axes"])
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-9)
    bounds = np.array([frame["local_x_m"], frame["local_y_m"]])
    corner = np.asarray(frame["point_origin"]) + bounds[:, 0] @ basis[:2]
    # The independent grading convention is positive inward, opposite the constructor.
    axes = basis.copy()
    axes[2] *= -1
    return {"size": np.ptp(bounds, axis=1), "origin": corner, "basis": axes}, -np.array(
        frame["local_z_m"][::-1]
    )


def prepare(station):
    patch, z_range = patch_frame()
    source, cloud, transform = station_data(DATA, f"scan{station}.ply")
    state = BeamCells(patch, transform[:3, 3])
    selected = []
    for offset in range(0, len(cloud), 180000):
        v = np.asarray(cloud[offset : offset + 180000], float) @ transform[:3, :3].T
        distance = np.linalg.norm(v, axis=1)
        ok = np.isfinite(distance) & (distance > 0)
        state.add(v[ok] / distance[ok, None], distance[ok], offset + np.flatnonzero(ok))
        xyz = v + transform[:3, 3]
        local = (xyz - patch["origin"]) @ patch["basis"].T
        inside = ((local[:, :2] >= 0) & (local[:, :2] < patch["size"])).all(axis=1)
        inside &= (local[:, 2] >= z_range[0]) & (local[:, 2] <= z_range[1])
        selected.append(local[inside])
    local = np.vstack(selected)
    depths = grid(local, patch["size"], STEP)
    occupied = np.floor(local[:, :2] / STEP).astype(int)
    n = np.bincount(
        occupied[:, 0] + occupied[:, 1] * depths.shape[1], minlength=depths.size
    )
    iy, ix = np.where(np.isfinite(depths))
    cells, ids, rays, end, depth, stats = state.select()
    output = OUT / f"scanner{station}-reference.npz"
    np.savez_compressed(
        output,
        sites=(np.c_[ix, iy] + 0.5) * STEP,
        depth=depths[iy, ix],
        ray_grid_ids=cells,
        ray_point_ids=ids,
        directions=rays,
        endpoint_range=end,
        endpoint_depth=depth,
        scanner_origin=state.start,
    )
    counts = {
        "all": int(depths.size),
        "no_return": int((n == 0).sum()),
        "one_or_two": int(((n > 0) & (n < 3)).sum()),
        "rejected_depth_spread": int((n >= 3).sum() - len(ix)),
        "accepted": len(ix),
    }
    assert sum(counts.values()) - counts["all"] == counts["all"]
    summary = {
        "frame_sha256": digest(HERE / "frame.json"),
        "protocol_sha256": digest(HERE / "grade-protocol.md"),
        "station_file": str(source),
        "station_sha256": digest(source),
        "alignment_sha256": digest(DATA / "scan_alignment.mlp"),
        "station_returns": len(cloud),
        "local_returns": len(local),
        "depth_cells": counts,
        "through_beams": stats,
        "scanner_origin_relative_to_lower_left_m": state.start.tolist(),
        "reference_arrays_sha256": digest(output),
    }
    save(HERE / f"scanner{station}-reference.json", summary)
    print(station, counts, stats["positive_cells"], flush=True)


def mesh_triangles(path, patch):
    scene = trimesh.load(path, force="scene", process=False)
    pieces = []
    for node in sorted(scene.graph.nodes_geometry):
        matrix, geom = scene.graph[node]
        mesh = scene.geometry[geom]
        source = trimesh.transform_points(mesh.vertices, matrix) @ GLB_TO_SOURCE
        local = (source - patch["origin"]) @ patch["basis"].T
        pieces.append(local[mesh.faces])
    return np.concatenate(pieces) if pieces else np.empty((0, 3, 3))


def ray_check(triangles, start, directions, first):
    """Trimesh uses an independent 3D R-tree and face-plane intersection."""
    if not len(directions) or not len(triangles):
        return 0
    _, good = trimesh.triangles.normals(triangles)
    idx = np.linspace(0, len(first) - 1, min(8, len(first)), dtype=int)
    origins = np.tile(start, (len(idx), 1))
    distances = np.full(len(idx), np.inf)
    if good.any():
        _, ray_ids, locations = trimesh.ray.ray_triangle.ray_triangle_id(
            triangles[good], origins, directions[idx], multiple_hits=False
        )
        distances[ray_ids] = np.linalg.norm(locations - origins[ray_ids], axis=1)
    np.testing.assert_allclose(first[idx], distances, atol=2e-5, rtol=0)
    return len(idx)


def evaluate(station):
    patch, _ = patch_frame()
    summary = read(HERE / f"scanner{station}-reference.json")
    refs = OUT / f"scanner{station}-reference.npz"
    assert summary["reference_arrays_sha256"] == digest(refs)
    assert summary["protocol_sha256"] == digest(HERE / "grade-protocol.md")
    assert summary["frame_sha256"] == digest(HERE / "frame.json")
    construction = HERE / "construction.json"
    model = read(construction)
    assert model["frame_sha256"] == summary["frame_sha256"]
    seal = model["exports"]
    arrays, results, normal, occluded = {}, {}, {}, {}
    with np.load(refs) as ref:
        truth, sites, start, rays, end = (
            ref[k]
            for k in (
                "depth",
                "sites",
                "scanner_origin",
                "directions",
                "endpoint_range",
            )
        )
        for method in METHODS:
            path = OUT / (method + ".glb")
            assert digest(path) == seal[method]
            tri = mesh_triangles(path, patch)
            pred, ambiguous = intersect(tri, sites)
            first = intersections(tri, start, rays)
            blocked = end - first > 0.08
            checks = ray_check(tri, start, rays, first)
            if method == "flat":
                assert np.isfinite(pred).all()
                np.testing.assert_allclose(pred, 0, atol=2e-5, rtol=0)
                np.testing.assert_allclose(
                    first, -start[2] / rays[:, 2], atol=2e-5, rtol=0
                )
            normal[method], occluded[method] = pred, blocked
            arrays[method + "_depth"], arrays[method + "_beam_range"] = pred, first
            results[method] = {
                "glb_sha256": seal[method],
                "triangles": len(tri),
                "multiple_distinct_surfaces_over_2mm": ambiguous,
                "depth": metrics(truth, pred),
                "ray": {
                    "positive_beams": len(end),
                    "mesh_intersections": int(np.isfinite(first).sum()),
                    "blocked_over_8cm": int(blocked.sum()),
                    "fraction_blocked": float(blocked.mean()) if len(end) else None,
                    "independent_trimesh_checks": checks,
                },
            }
        for method in METHODS:
            for baseline in ("flat", "sparse"):
                if baseline == method:
                    continue
                row = changes(truth, normal[baseline], normal[method])
                new = np.isfinite(normal[method]) & ~np.isfinite(normal[baseline])
                row["new_hits_correct_within_5cm"] = int(
                    (np.abs(normal[method][new] - truth[new]) <= 0.05).sum()
                )
                row["new_hits_error_over_5cm"] = int(
                    new.sum() - row["new_hits_correct_within_5cm"]
                )
                row["rays_newly_blocked"] = int(
                    (~occluded[baseline] & occluded[method]).sum()
                )
                row["rays_cleared"] = int(
                    (occluded[baseline] & ~occluded[method]).sum()
                )
                results[method]["vs_" + baseline] = row
    measurements = OUT / f"scanner{station}-predictions.npz"
    np.savez_compressed(measurements, **arrays)
    receipt = {
        "reference": summary,
        "construction_sha256": digest(construction),
        "prediction_arrays_sha256": digest(measurements),
        "methods": results,
    }
    save(HERE / f"scanner{station}-grade.json", receipt)
    print(
        station,
        {
            m: (
                results[m]["depth"]["hit"],
                results[m]["depth"]["correct_within_5cm"],
                results[m]["ray"]["blocked_over_8cm"],
            )
            for m in METHODS
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["prepare", "evaluate"])
    parser.add_argument("--station", required=True, type=int, choices=[2, 3])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (prepare if args.action == "prepare" else evaluate)(args.station)
