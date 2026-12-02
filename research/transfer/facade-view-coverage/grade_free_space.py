"""Count independent measured scanner rays prematurely occluded by real facade triangles."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import shapely
import trimesh
from grade_relief import THIRD_STATION_SCOPE, digest, evaluation_station

from worldblox.export import write_json

STEP = 0.04
BEHIND = 0.15
GUARD = 0.08
DEFAULT_METHODS = ("full_flat", "relief4", "relief8", "relief12", "locked")


class BeamCells:
    def __init__(self, patch, origin):
        self.patch = patch
        self.basis = np.asarray(patch["basis"])
        self.start = (origin - patch["origin"]) @ self.basis.T
        size = np.asarray(patch["size"])
        self.wh = np.rint(size / STEP).astype(int)
        np.testing.assert_allclose(self.wh * STEP, size, atol=1e-7)
        n = int(self.wh.prod())
        self.all = np.zeros(n, dtype=np.int64)
        self.behind = np.zeros_like(self.all)
        self.best_depth = np.full(n, np.inf)
        self.end = np.full((n, 3), np.nan)
        self.ids = np.full(n, -1, dtype=np.int64)
        self.grazing = 0
        center = (np.asarray(patch["origin"]) + size * 0.5 @ self.basis[:2]) - origin
        dist = np.linalg.norm(center)
        self.aim = center / dist
        radius_ratio = np.linalg.norm(size) * 0.5 / dist
        self.min_dot = np.sqrt(1 - radius_ratio**2) - 1e-9 if radius_ratio < 1 else -1

    def add(self, directions, ranges, ids):
        if self.start[2] > -0.20:
            return
        cone = directions @ self.aim >= self.min_dot
        local = directions[cone] @ self.basis.T
        inward = local[:, 2] > 1e-10
        local = local[inward]
        if not len(local):
            return
        r = ranges[cone][inward]
        index = ids[cone][inward]
        plane_xy = self.start[:2] - self.start[2] * local[:, :2] / local[:, 2, None]
        inside = (
            (plane_xy >= 0.02) & (plane_xy <= np.asarray(self.patch["size"]) - 0.02)
        ).all(axis=1)
        nongrazing = local[:, 2] >= 0.5
        self.grazing += int((inside & ~nongrazing).sum())
        keep = inside & nongrazing
        if not keep.any():
            return
        ij = np.floor(plane_xy[keep] / STEP).astype(int)
        cell = ij[:, 0] + ij[:, 1] * self.wh[0]
        self.all += np.bincount(cell, minlength=len(self.all))
        ends = self.start + local[keep] * r[keep, None]
        good = ends[:, 2] >= BEHIND
        cell, ends, index = cell[good], ends[good], index[keep][good]
        if not len(cell):
            return
        self.behind += np.bincount(cell, minlength=len(self.all))
        order = np.lexsort((index, ends[:, 2], cell))
        unique, first = np.unique(cell[order], return_index=True)
        pick = order[first]
        smaller = ends[pick, 2] < self.best_depth[unique]
        c, p = unique[smaller], pick[smaller]
        self.best_depth[c] = ends[p, 2]
        self.end[c] = ends[p]
        self.ids[c] = index[p]

    def select(self):
        enough = self.behind >= 3
        keep = enough & (5 * self.behind >= 4 * self.all)
        cells = np.flatnonzero(keep)
        directions = self.end[cells] - self.start
        distance = np.linalg.norm(directions, axis=1)
        counts = {
            "grid_cells": len(self.all),
            "all_accepted_direction_assignments": int(self.all.sum()),
            "raw_positive_ray_assignments": int(self.behind.sum()),
            "directions_rejected_for_grazing": self.grazing,
            "cells_without_directions": int((self.all == 0).sum()),
            "observed_cells_no_positive": int(
                ((self.all > 0) & (self.behind == 0)).sum()
            ),
            "cells_only_one_or_two_positive": int(((self.behind > 0) & ~enough).sum()),
            "cells_with_mixed_evidence_rejected": int((enough & ~keep).sum()),
            "positive_cells": len(cells),
            "patch_rejected_scanner_side": int(self.start[2] > -0.2),
        }
        assert len(self.all) == sum(
            counts[k]
            for k in (
                "cells_without_directions",
                "observed_cells_no_positive",
                "cells_only_one_or_two_positive",
                "cells_with_mixed_evidence_rejected",
                "positive_cells",
            )
        )
        return (
            cells,
            self.ids[cells],
            directions / distance[:, None],
            distance,
            self.best_depth[cells],
            counts,
        )


def intersections(tri, start, rays):
    """Perspective broad phase; double-sided Möller–Trumbore is evaluated in true 3D."""
    first = np.full(len(rays), np.inf)
    if not len(rays) or not len(tri):
        return first
    v = tri - start
    if np.min(v[:, :, 2]) <= 1e-7:
        raise ValueError(
            "A triangle crosses the scanner plane; perspective bounds unsupported"
        )
    proj = start[:2] - start[2] * v[:, :, :2] / v[:, :, 2, None]
    lookup = shapely.STRtree(shapely.polygons(proj))
    sites = start[:2] - start[2] * rays[:, :2] / rays[:, 2, None]
    tol = 1e-8
    queries = shapely.box(*(sites - tol).T, *(sites + tol).T)
    rid, tid = lookup.query(queries)
    a, b, c = tri[tid, 0], tri[tid, 1], tri[tid, 2]
    e1, e2 = b - a, c - a
    cross = np.cross(rays[rid], e2)
    dot = lambda a, b: np.einsum("ij,ij->i", a, b)
    det = dot(e1, cross)
    ok = abs(det) > 1e-12
    if not ok.any():
        return first
    ids = rid[ok]
    diff = start - a[ok]
    q = np.cross(diff, e1[ok])
    u = dot(diff, cross[ok]) / det[ok]
    v = dot(rays[ids], q) / det[ok]
    t = dot(e2[ok], q) / det[ok]
    hit = (u >= -tol) & (v >= -tol) & (u + v <= 1 + tol) & (t > 1e-7)
    np.minimum.at(first, ids[hit], t[hit])
    return first


def load_meshes(base, manifest, methods):
    scenes = {}
    for m in methods:
        fn = manifest["assets"][m]
        if fn is None:
            scenes[m] = None
            continue
        file = base / fn
        assert digest(file) == manifest["sha256"][m]
        scene = trimesh.load(file, force="scene", process=False)
        assert {p["methods"][m]["node"] for p in manifest["patches"]} - {None} == set(
            scene.graph.nodes_geometry
        )
        scenes[m] = scene
    return scenes


def physical(scene, state, method, rays, axes, *, cross_check_diagnostics=None):
    record = state.patch["methods"][method]
    if record["node"] is None:
        assert record["triangles"] == 0
        return np.full(len(rays), np.inf)
    matrix, geometry = scene.graph[record["node"]]
    mesh = scene.geometry[geometry]
    assert len(mesh.faces) == record["triangles"]
    xyz = trimesh.transform_points(mesh.vertices, matrix) @ axes
    local = (xyz - state.patch["origin"]) @ state.basis.T
    triangles = local[mesh.faces]
    # Primary mathematical intersections receive every submitted face.
    first = intersections(triangles, state.start, rays)
    _, valid_for_trimesh = trimesh.triangles.normals(triangles)
    if cross_check_diagnostics is not None:
        cross_check_diagnostics[method] = int((~valid_for_trimesh).sum())
    if len(rays):
        # Independently test a bounded deterministic subset with trimesh's 3D R-tree,
        # face planes and barycentric containment (no projective broad phase).
        indices = np.linspace(0, len(rays) - 1, min(5, len(rays)), dtype=int)
        probe = rays[indices]
        origins = np.tile(state.start, (len(probe), 1))
        independent = np.full(len(probe), np.inf)
        if valid_for_trimesh.any():
            # ray_triangle_id raises on candidates without a valid 3D plane.
            # Actual vertical triangles still participate in this oblique test.
            candidates = (
                triangles if valid_for_trimesh.all() else triangles[valid_for_trimesh]
            )
            _, ray_ids, locations = trimesh.ray.ray_triangle.ray_triangle_id(
                candidates, origins, probe, multiple_hits=False
            )
            if len(ray_ids):
                independent[ray_ids] = np.linalg.norm(
                    locations - origins[ray_ids], axis=1
                )
        np.testing.assert_allclose(first[indices], independent, atol=2e-5, rtol=0)
    return first


def grade_values(pred, depth, methods):
    all_rows = {}
    for j, name in enumerate(methods):
        advance = pred[:, j]
        blocked = advance > GUARD
        near = depth < 0.60
        positive = advance[blocked]
        row = {
            "positive_beams": len(advance),
            "any_mesh_intersection": int(np.isfinite(advance).sum()),
            "premature_over_8cm": int(blocked.sum()),
            "fraction_blocked_over_8cm": float(blocked.mean())
            if len(blocked)
            else None,
            "premature_over_5cm": int((advance > 0.05).sum()),
            "premature_over_10cm": int((advance > 0.10).sum()),
            "premature_over_50cm": int((advance > 0.50).sum()),
            "advance_median_p90_max_m_on_blocked": np.quantile(
                positive, [0.5, 0.9, 1]
            ).tolist()
            if len(positive)
            else [],
            "near_endpoint_depth_015_to_060m": {
                "positive": int(near.sum()),
                "blocked": int((blocked & near).sum()),
            },
            "deep_endpoint_depth_at_least_060m": {
                "positive": int((~near).sum()),
                "blocked": int((blocked & ~near).sum()),
            },
        }
        for control in ["full_flat", "relief4"]:
            old = pred[:, methods.index(control)] > GUARD
            row["vs_" + control] = {
                "avoided": int((old & ~blocked).sum()),
                "introduced": int((~old & blocked).sum()),
            }
        all_rows[name] = row
    return all_rows


def run(region, root, methods, output_root, station="scan2.ply"):
    import relief
    from survey import station_data

    start = perf_counter()
    folder, definitions, omitted = relief.regions(region)
    base = root / region
    manifest = relief.read(base / "manifest.json")
    assert [p["key"] for p in definitions] == [
        p["key"] for p in manifest["patches"]
    ] and omitted == manifest["omitted"]
    for a, b in zip(definitions, manifest["patches"], strict=True):
        assert all(a[k] == b[k] for k in ["size", "origin", "basis"])
    label = evaluation_station(folder, region, manifest["source_station"], station)
    prefix = "" if station == "scan2.ply" else label + "-"
    path, cloud, T = station_data(folder, station)
    scan_hash = digest(path)
    assert scan_hash != manifest["source_sha256"]
    states = [BeamCells(p, T[:3, 3]) for p in manifest["patches"]]
    scenes = load_meshes(base, manifest, methods)
    source_ready = perf_counter()
    valid_count = 0
    for offset in range(0, len(cloud), 180000):
        ray = np.asarray(cloud[offset : offset + 180000], float) @ T[:3, :3].T
        ranges = np.linalg.norm(ray, axis=1)
        use = np.isfinite(ranges) & (ranges > 0)
        unit = ray[use] / ranges[use, None]
        indices = np.flatnonzero(use) + offset
        distance = ranges[use]
        valid_count += len(unit)
        for st in states:
            st.add(unit, distance, indices)
    selected = perf_counter()
    by_id = {}
    rows = []
    arrays = {}
    for st in states:
        p = st.patch
        cells, idx, rays, end, d, counts = st.select()
        excluded = {method: 0 for method in methods}
        hits = np.column_stack(
            [
                physical(
                    scenes[m],
                    st,
                    m,
                    rays,
                    relief.SOURCE_TO_GLTF,
                    cross_check_diagnostics=excluded,
                )
                for m in methods
            ]
        )
        if len(cells):
            # Independent analytic plane crossing vs an intersection with the emitted full-plane GLB.
            full = hits[:, methods.index("full_flat")]
            np.testing.assert_allclose(
                full, -st.start[2] / rays[:, 2], atol=2e-5, rtol=0
            )
        premature = end[:, None] - hits
        by_id[p["key"]] = (premature, d, counts)
        rows.append(
            {
                "key": p["key"],
                "group": p["group"],
                "station_in_patch_frame": st.start.tolist(),
                "trimesh_crosscheck_excluded_3d_degenerate": excluded,
                "independent_3d_ray_checks": min(5, len(cells))
                * sum(p["methods"][m]["node"] is not None for m in methods),
                "counts": counts,
                "methods": grade_values(premature, d, methods),
            }
        )
        arrays[p["key"] + "_geometry"] = np.column_stack([cells, idx, rays, end, d])
        arrays[p["key"] + "_hit_range"] = np.where(np.isfinite(hits), hits, np.nan)

    def report(group):
        sets = [by_id[r["key"]] for r in group]
        advances = np.concatenate([s[0] for s in sets])
        d = np.concatenate([s[1] for s in sets])
        return {
            "patches": len(sets),
            "counts": dict(sum((Counter(s[2]) for s in sets), Counter())),
            "methods": grade_values(advances, d, methods),
        }

    out = (output_root or root) / region
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / (prefix + "free-space-rays.npz"), **arrays)
    result = {
        "scope": f"Filtered {station[:-4]}-to-endpoint rays through the footprint of each isolated physical target patch. Counts are patch assignments; control holes can avoid blockage, and transmission/reflection and survey registration limit interpretation.",
        "scene": region,
        "trimesh_crosscheck_geometry": {
            "double_3d_area_tolerance_m2": float(trimesh.constants.tol.zero),
            "reason": "The secondary trimesh R-tree check requires a defined 3D face plane. Its normal-validity mask preserves nondegenerate vertical faces. The primary true beam intersection receives all submitted faces.",
            "excluded_by_method": {
                m: sum(r["trimesh_crosscheck_excluded_3d_degenerate"][m] for r in rows)
                for m in methods
            },
        },
        "protocol_sha256": digest(Path(__file__).with_name("free-space-protocol.md")),
        "construction_manifest_sha256": digest(base / "manifest.json"),
        "mesh_sha256": {
            k: manifest["sha256"][k] for k in methods if k in manifest["sha256"]
        },
        "evaluation_station": station,
        "evaluation_sha256": scan_hash,
        "alignment_sha256": digest(folder / "scan_alignment.mlp"),
        "station_world_xyz": T[:3, 3].tolist(),
        "evaluation_scan_points": len(cloud),
        "finite_nonzero_directions": valid_count,
        "arrays_sha256": digest(out / (prefix + "free-space-rays.npz")),
        "array_columns": {
            "geometry": [
                "linear_cell",
                "raw_PLY_index",
                "unit_right",
                "unit_up",
                "unit_inward",
                "observed_range_m",
                "observed_endpoint_normal_depth_m",
            ],
            "hit_range": list(methods),
        },
        "timing_s": {
            "loading_and_hashes": source_ready - start,
            "raw_beam_cell_selection": selected - source_ready,
            "true_ray_audit": perf_counter() - selected,
        },
        "groups": {
            g: report([r for r in rows if r["group"] == g])
            for g in sorted({r["group"] for r in rows})
        },
        "all_patch_assignments": report(rows),
        "patches": rows,
    }
    if station == "scan3.ply":
        result["scope"] += " " + THIRD_STATION_SCOPE
    write_json(out / (prefix + "free-space-grades.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region", choices=("courtyard", "facade"))
    parser.add_argument(
        "--root", type=Path, default=Path("build/facade-view-coverage/simplified")
    )
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--station", choices=("scan2.ply", "scan3.ply"), default="scan2.ply"
    )
    args = parser.parse_args()
    methods = tuple(dict.fromkeys([*DEFAULT_METHODS, *args.method]))
    result = run(args.region, args.root, methods, args.output_root, args.station)
    print(args.region, result["all_patch_assignments"]["counts"]["positive_cells"])
