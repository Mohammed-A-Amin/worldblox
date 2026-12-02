"""Grade two regenerated surface patches at identical independent world-space sites and rays."""

import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "facade-view-coverage"))
from grade_free_space import BeamCells
from grade_free_space import physical as ray_hits
from grade_relief import changes, metrics
from grade_relief import physical as sample_surface
from relief import SOURCE_TO_GLTF, grid
from survey import station_data

from build import BASE, HERE, METHOD, ROOT, K, digest, read, scene_asset, write_json

STEPSIZE = 0.04


def prism(p):
    return np.asarray(p["origin"]) + np.array(
        list(product([0, p["size"][0]], [0, p["size"][1]], [-0.2, 0.6]))
    ) @ np.asarray(p["basis"])


def common(before, after):
    basis = np.array(after["basis"])
    base = np.array(after["origin"])
    both = (np.vstack([prism(before), prism(after)]) - base) @ basis.T
    lo = np.floor(both.min(0) / STEPSIZE + 1e-7) * STEPSIZE
    hi = np.ceil(both.max(0) / STEPSIZE - 1e-7) * STEPSIZE
    rect = {
        "key": before["key"],
        "origin": (base + lo[:2] @ basis[:2]).tolist(),
        "basis": basis.tolist(),
        "size": (hi[:2] - lo[:2]).tolist(),
        "depth_range_m": [lo[2], hi[2]],
        "methods": {
            "before": before["methods"][METHOD],
            "after": after["methods"][METHOD],
        },
    }
    cmp = (np.vstack([prism(before), prism(after)]) - rect["origin"]) @ basis.T
    assert (cmp[:, :2] >= -1e-6).all() and (
        cmp[:, :2] <= np.asarray(rect["size"]) + 1e-6
    ).all()
    return rect


def gather(station, patches):
    path, scan, T = station_data(ROOT.parents[1] / "facade/dslr_scan_eval", station)
    states = {k: BeamCells(p, T[:3, 3]) for k, p in patches.items()}
    local = {k: [] for k in patches}
    geometry = {}
    for k, p in patches.items():
        xy, zz = p["size"], p["depth_range_m"]
        ext = (
            np.array(list(product([0, xy[0]], [0, xy[1]], zz))) @ p["basis"]
            + p["origin"]
        )
        geometry[k] = (
            np.array(p["basis"]),
            np.array(p["origin"]),
            ext.min(0) - 1e-10,
            ext.max(0) + 1e-10,
        )
    for i in range(0, len(scan), 220000):
        v = np.asarray(scan[i : i + 220000], float) @ T[:3, :3].T
        ranges = np.linalg.norm(v, axis=1)
        valid = np.isfinite(ranges) & (ranges > 0)
        idx = np.flatnonzero(valid)
        dirs = v[valid] / ranges[valid, None]
        xyz = v + T[:3, 3]
        for k, (basis, origin, lo, hi) in geometry.items():
            p = patches[k]
            states[k].add(dirs, ranges[valid], idx + i)
            aabb = ((xyz >= lo) & (xyz <= hi)).all(axis=1)
            if aabb.any():
                points = (xyz[aabb] - origin) @ basis.T
                inside = ((points[:, :2] >= 0) & (points[:, :2] < p["size"])).all(
                    axis=1
                )
                inside &= (points[:, 2] >= p["depth_range_m"][0]) & (
                    points[:, 2] <= p["depth_range_m"][1]
                )
                local[k].append(points[inside])
    return (
        {k: np.vstack(rows) if rows else np.empty((0, 3)) for k, rows in local.items()},
        states,
        {
            "station": station,
            "station_sha256": digest(path),
            "station_origin_m": T[:3, 3].tolist(),
            "source_vertices": len(scan),
        },
    )


def beam_summary(a, b):
    early = [t > 0.08 for t in (a, b)]
    return {
        "supported_through_rays": len(a),
        "before_early_over_8cm": int(early[0].sum()),
        "after_early_over_8cm": int(early[1].sum()),
        "new_early": int((~early[0] & early[1]).sum()),
        "resolved_early": int((early[0] & ~early[1]).sum()),
        "before_any_intersection": int(np.isfinite(a).sum()),
        "after_any_intersection": int(np.isfinite(b).sum()),
    }


def metrics_both(zz, a, b):
    return {
        "before": metrics(zz, a),
        "after": metrics(zz, b),
        "paired_site_changes": changes(zz, a, b),
    }


def compare_station(station, patches, scenes):
    local, states, ref = gather(station, patches)
    groups = {}
    arrays = {}
    total = []
    ray_total = []
    for k, p in patches.items():
        depths = grid(local[k], p["size"], STEPSIZE)
        y, x = np.where(np.isfinite(depths))
        sites = np.column_stack([x + 0.5, y + 0.5]) * STEPSIZE
        z = depths[y, x]
        pred = [
            sample_surface(p, arm, scenes[arm], sites, SOURCE_TO_GLTF)[0]
            for arm in ("before", "after")
        ]
        depth_counts = metrics_both(z, *pred)
        total.append(np.column_stack([z, *pred]))
        st = states[k]
        cell, ids, dirs, end, _, counts = st.select()
        advance = [
            end - ray_hits(scenes[arm], st, arm, dirs, SOURCE_TO_GLTF)
            for arm in ("before", "after")
        ]
        beams = beam_summary(*advance)
        ray_total.append(np.column_stack(advance))
        groups[k] = {
            "common_reference": p,
            "filtered_cloud_points": len(local[k]),
            "valid_depth_cells": len(z),
            "depth": depth_counts,
            "beams": beams,
            "ray_selection": counts,
        }
        arrays[k + "_cell_ij"] = np.column_stack([x, y]).astype("i4")
        arrays[k + "_world_xyz"] = (
            np.array(p["origin"]) + np.column_stack([sites, z]) @ p["basis"]
        )
        arrays[k + "_reference_before_after"] = np.column_stack([z, *pred])
        arrays[k + "_beam_raw_ply_index"] = ids
        arrays[k + "_beam_reference_cell"] = cell
        arrays[k + "_beam_unit_world"] = dirs @ p["basis"]
        arrays[k + "_beam_measured_range_and_advances"] = np.column_stack(
            [end, *advance]
        )
    data = np.vstack(total)
    rr = np.vstack(ray_total)
    f = ROOT / f"{station[:-4]}-world-sites.npz"
    np.savez_compressed(f, **arrays)
    return {
        "reference": ref,
        "patches": groups,
        "site_arrays_sha256": digest(f),
        "all_patch_assignments": {
            "depth": metrics_both(*data.T),
            "beams": beam_summary(*rr.T),
        },
    }


def main():
    s = read(HERE / "seal.json")
    old, oldsc, oldp = scene_asset(BASE / "final-surface/facade")
    new, newsc, newp = scene_asset(ROOT / "final-surface/facade")
    assert [digest(oldp), digest(newp)] == [
        s["f40_original_sha256"],
        s["composition_sha256"],
    ]
    by_key = [{p["key"]: p for p in m["patches"]} for m in (old, new)]
    patches = {k: common(by_key[0][k], by_key[1][k]) for k in K}
    regions = {}
    oriq = read(BASE / "survey-facade-a-local.json")["openings"]
    newq = read(ROOT.parent / "a-correct.json")["openings"]
    for k in K:
        i = int(k.split("-")[1])
        a, b = np.array(oriq[i]["corners_m"]), np.array(newq[i]["corners_m"])
        regions[k] = {
            "opening_center_move_m": np.linalg.norm(a.mean(0) - b.mean(0)),
            "corner_moves_m": np.linalg.norm(a - b, axis=1).tolist(),
            "before_after_scan1_input_returns": [p[k]["input_returns"] for p in by_key],
            "before_after_triangles": [
                p[k]["methods"][METHOD]["triangles"] for p in by_key
            ],
        }
    results = {}
    for station in ("scan2.ply", "scan3.ply"):
        results[station] = compare_station(
            station, patches, {"before": oldsc, "after": newsc}
        )
        print(station, results[station]["all_patch_assignments"], flush=True)
    write_json(
        HERE / "results.json",
        {
            "seal_sha256": digest(HERE / "seal.json"),
            "movements": regions,
            "total_before_after_triangles": [
                sum(p["methods"][METHOD]["triangles"] for p in m["patches"])
                for m in (old, new)
            ],
            "stations": results,
        },
    )


if __name__ == "__main__":
    main()
