"""Grade physical relief triangles using 4 cm cells from the second registered laser station."""

import argparse
import hashlib
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import shapely
import trimesh

from worldblox.export import write_json

STEP = 0.04
XY_TOLERANCE = 2e-5
DOUBLE_AREA_TOLERANCE_M2 = 1e-12
METHODS = ("full_flat", "flat", "median", "relief4", "relief8", "relief12")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


THIRD_STATION_SCOPE = (
    "Station 3 was not used for F37–F39 cell-depth or ray-through grades. "
    "Earlier F32 evaluation pooled scan stations for nearest-perimeter measurements; "
    "the patch set and survey registration were previously used."
)


def evaluation_station(folder, region, construction, station):
    stations = sorted(
        m.get("filename")
        for m in ET.parse(folder / "scan_alignment.mlp").getroot().findall(".//MLMesh")
    )
    if (
        construction != stations[0]
        or station not in stations[1:]
        or station not in {"scan2.ply", "scan3.ply"}
    ):
        raise ValueError("Unregistered or construction scanner station")
    if station == "scan3.ply" and region != "facade":
        raise ValueError("Only the external facade has the third registered station")
    return "station" + station.removeprefix("scan").removesuffix(".ply")


def intersect(triangles, sites, *, diagnostics=None):
    """Interpolate frontmost actual depth. A 20 μm XY edge tolerance handles float32 GLB."""
    out = np.full(len(sites), np.nan)
    if not np.isfinite(triangles).all():
        raise ValueError("Non-finite physical relief triangle")
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    v = (b - a)[:, :2]
    w = (c - a)[:, :2]
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    denom = cross(v, w)
    valid = abs(denom) > DOUBLE_AREA_TOLERANCE_M2
    if diagnostics is not None:
        excluded = np.flatnonzero(~valid)
        areas = 0.5 * np.linalg.norm(
            np.cross(b[excluded] - a[excluded], c[excluded] - a[excluded]), axis=1
        )
        collapsed = 2 * areas <= DOUBLE_AREA_TOLERANCE_M2
        diagnostics.update(
            {
                "triangles_total": len(triangles),
                "skipped_by_projected_area": len(excluded),
                "true_3d_degenerate": int(collapsed.sum()),
                "edge_on_with_positive_3d_area": int((~collapsed).sum()),
                "skipped_total_3d_area_m2": float(areas.sum()),
                "skipped_faces": [
                    {
                        "face_index": int(idx),
                        "projected_area_m2": 0.5 * abs(denom[idx]),
                        "true_3d_area_m2": float(area),
                        "true_3d_degenerate": bool(flag),
                    }
                    for idx, area, flag in zip(excluded, areas, collapsed, strict=True)
                ],
            }
        )
    if not valid.any() or not len(sites):
        return out, 0
    if not valid.all():
        # A wall-normal section has no unique surface depth on a projected line.
        # Keep the submitted triangles unchanged for the independent oblique-ray audit.
        triangles, a, v, w, denom = (
            triangles[valid],
            a[valid],
            v[valid],
            w[valid],
            denom[valid],
        )
    poly = shapely.polygons(triangles[:, :, :2])
    tree = shapely.STRtree(poly)
    boxes = shapely.box(*(sites - XY_TOLERANCE).T, *(sites + XY_TOLERANCE).T)
    i, j = tree.query(boxes)
    d = sites[i] - a[j, :2]
    ub = cross(d, w[j]) / denom[j]
    uc = cross(v[j], d) / denom[j]
    ua = 1 - ub - uc
    # Each barycentric weight is signed edge distance divided by its altitude.
    # Round-off near shared edges may create several equivalent intersections.
    scale = XY_TOLERANCE / abs(denom[j])
    keep = (
        (ua >= -scale * np.linalg.norm(w[j] - v[j], axis=1))
        & (ub >= -scale * np.linalg.norm(w[j], axis=1))
        & (uc >= -scale * np.linalg.norm(v[j], axis=1))
    )
    i, j = i[keep], j[keep]
    weights = np.maximum(np.column_stack((ua[keep], ub[keep], uc[keep])), 0.0)
    z = (weights * triangles[j, :, 2]).sum(axis=1) / weights.sum(axis=1)
    low = np.full(len(sites), np.inf)
    high = np.full(len(sites), -np.inf)
    np.minimum.at(low, i, z)
    np.maximum.at(high, i, z)
    hit = np.isfinite(low)
    out[hit] = low[hit]
    return out, int(((high[hit] - low[hit]) > 0.002).sum())


def physical(patch, method, scene, sites, inverse_axes, *, diagnostics=None):
    member = patch["methods"][method]
    if member["node"] is None:
        if member["triangles"]:
            raise ValueError("Missing node declares physical triangles")
        return intersect(np.empty((0, 3, 3)), sites, diagnostics=diagnostics)
    transform, name = scene.graph[member["node"]]
    mesh = scene.geometry[name]
    if len(mesh.faces) != member["triangles"]:
        raise ValueError("Triangle count differs from sealed construction")
    basis = np.asarray(patch["basis"])
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-7, rtol=0)
    source_xyz = trimesh.transform_points(mesh.vertices, transform) @ inverse_axes
    local = (source_xyz - patch["origin"]) @ basis.T
    return intersect(local[mesh.faces], sites, diagnostics=diagnostics)


def metrics(truth, pred):
    hit = np.isfinite(pred)
    loss = abs(truth[hit] - pred[hit])
    correct = int((loss <= 0.05).sum())
    return {
        "observed": len(truth),
        "hit": int(hit.sum()),
        "missing": int((~hit).sum()),
        "correct_within_5cm": correct,
        "correct_fraction_of_all_observed": correct / len(truth)
        if len(truth)
        else None,
        "mae_m": float(loss.mean()) if len(loss) else None,
        "median_abs_m": float(np.median(loss)) if len(loss) else None,
        "p90_abs_m": float(np.quantile(loss, 0.9)) if len(loss) else None,
    }


def changes(truth, control, pred):
    hit_b = np.isfinite(control)
    hit_p = np.isfinite(pred)
    common = hit_b & hit_p
    a, b = abs(control - truth), abs(pred - truth)
    delta = b[common] - a[common]
    good_b = hit_b & (a <= 0.05)
    good_p = hit_p & (b <= 0.05)
    return {
        "common": int(common.sum()),
        "common_mae_control_candidate_m": [
            float(a[common].mean()),
            float(b[common].mean()),
        ]
        if len(delta)
        else [],
        "error_improved_over_5cm": int((delta < -0.05).sum()),
        "error_harmed_over_5cm": int((delta > 0.05).sum()),
        "corrected_within_5cm_including_new_hits": int((good_p & ~good_b).sum()),
        "formerly_correct_now_incorrect_hit": int((good_b & hit_p & ~good_p).sum()),
        "formerly_correct_now_missing": int((good_b & ~hit_p).sum()),
        "net_correct_within_5cm": int(good_p.sum() - good_b.sum()),
        "lost_hits": int((hit_b & ~hit_p).sum()),
        "new_hits": int((~hit_b & hit_p).sum()),
    }


def summarize(data, counts, source, methods, comparators, label):
    depth = data[:, 0]
    common = np.isfinite(data).all(axis=1)
    all_methods = {}
    for col, name in enumerate(methods, 1):
        pred = data[:, col]
        stats = metrics(depth, pred)
        stats["triangles"] = counts[name]
        cuts = {
            "front_within_3cm": abs(depth) <= 0.03,
            "recess_at_least_8cm": depth >= 0.08,
        }
        stats["subsets"] = {
            band: metrics(depth[mask], pred[mask]) for band, mask in cuts.items()
        }
        rec = depth >= 0.08
        rec_hat = np.isfinite(pred) & (pred >= 0.08)
        stats["recess_classification"] = {
            "observed_recess": int(rec.sum()),
            "predicted_recess_hits": int(rec_hat.sum()),
            "true_recess_hits": int((rec & rec_hat).sum()),
            "false_recess_hits": int((~rec & rec_hat).sum()),
        }
        for ctrl in comparators:
            if ctrl != name:
                stats["vs_" + ctrl] = changes(
                    depth, data[:, 1 + methods.index(ctrl)], pred
                )
        stats["on_all_methods_common"] = metrics(depth[common], pred[common])
        all_methods[name] = stats
    return {
        "all_grid_positions": source["grid"],
        f"accepted_{label}_cells": len(depth),
        f"{label}_local_returns": source["returns"],
        "all_methods_common_sites": int(common.sum()),
        "triangles": dict(counts),
        "methods": all_methods,
    }


def run(region, root=None, extra_comparators=(), station="scan2.ply"):
    import relief

    start = perf_counter()
    base = (root or relief.OUT / "relief") / region
    manifest = relief.read(base / "manifest.json")
    methods = tuple(m for m in METHODS if m in manifest["assets"]) + tuple(
        sorted(set(manifest["assets"]) - set(METHODS))
    )
    required = {"full_flat", "flat", "median", "relief4"}
    if not required <= set(methods):
        raise ValueError("Missing fixed physical controls in manifest")
    comparators = tuple(
        dict.fromkeys(("full_flat", "flat", "median", *extra_comparators))
    )
    if not set(comparators) <= set(methods):
        raise ValueError("Named comparison control missing from manifest")
    folder, definitions, omitted = relief.regions(region)
    assert [p["key"] for p in definitions] == [
        p["key"] for p in manifest["patches"]
    ] and omitted == manifest["omitted"]
    for p, m in zip(definitions, manifest["patches"], strict=True):
        assert all(p[k] == m[k] for k in ("origin", "size", "basis", "group"))
    label = evaluation_station(folder, region, manifest["source_station"], station)
    scenes = {}
    for method, name in manifest["assets"].items():
        if name is None:
            scenes[method] = None
            continue
        path = base / name
        if digest(path) != manifest["sha256"][method]:
            raise ValueError("Sealed GLB changed: " + name)
        scenes[method] = trimesh.load(path, force="scene", process=False)
        expected = {p["methods"][method]["node"] for p in manifest["patches"]} - {None}
        assert expected == set(scenes[method].graph.nodes_geometry)
    assets_loaded = perf_counter()
    points = relief.collect(folder, station, manifest["patches"])
    collected = perf_counter()
    rows = []
    table = {}
    sample_arrays = {}
    face_checks = {}
    for patch in manifest["patches"]:
        key = patch["key"]
        grid = relief.grid(points[key], patch["size"], STEP)
        iy, ix = np.nonzero(np.isfinite(grid))
        sites = (np.column_stack((ix, iy)) + 0.5) * STEP
        truth = grid[iy, ix]
        outputs = []
        overlaps = {}
        counts = Counter()
        face_checks[key] = {m: {} for m in methods}
        for method in methods:
            pred, overlaps[method] = physical(
                patch,
                method,
                scenes[method],
                sites,
                relief.SOURCE_TO_GLTF,
                diagnostics=face_checks[key][method],
            )
            outputs.append(pred)
            counts[method] = patch["methods"][method]["triangles"]
        data = np.column_stack([truth, *outputs])
        if not np.isfinite(data[:, 1]).all() or (
            len(truth) and abs(data[:, 1]).max() > 0.0001
        ):
            raise ValueError(
                "Complete flat failed to cover observed cells or left the base plane: "
                + key
            )
        masks = np.isfinite(data)
        if not np.array_equal(masks[:, 2], masks[:, 3]) or not np.array_equal(
            masks[:, 2], masks[:, 4]
        ):
            raise ValueError(
                "The same topology must cover identical held-out sites: " + key
            )
        evidence = Counter({"grid": grid.size, "returns": len(points[key])})
        sample_arrays["xy_" + key] = sites
        sample_arrays["depths_" + key] = data
        summary = summarize(data, counts, evidence, methods, comparators, label)
        rows.append(
            {
                "key": key,
                "group": patch["group"],
                "multiple_depths_at_ray": overlaps,
                **summary,
            }
        )
        table[key] = (data, counts, evidence)

    def aggregate(group):
        chunks = [table[r["key"]] for r in group]
        block = (
            np.concatenate([x[0] for x in chunks])
            if chunks
            else np.empty((0, 1 + len(methods)))
        )
        return summarize(
            block,
            sum((x[1] for x in chunks), Counter()),
            sum((x[2] for x in chunks), Counter()),
            methods,
            comparators,
            label,
        )

    samples_file = base / (label + "-depths.npz")
    np.savez_compressed(samples_file, **sample_arrays)
    result = {
        "region": region,
        "sample_depth_columns": [label, *methods],
        "sample_coordinates": f"xy_<patch> = right,up metres; depths_<patch> = {label} and named GLB variants; NaN = no physical intersection",
        "sample_arrays_file": samples_file.name,
        "sample_arrays_sha256": digest(samples_file),
        "manifest_sha256": digest(base / "manifest.json"),
        "source_station": manifest["source_station"],
        "source_sha256": manifest["source_sha256"],
        "reference_station": station,
        "reference_sha256": digest(folder / station),
        "registration_sha256": digest(folder / "scan_alignment.mlp"),
        "asset_sha256": manifest["sha256"],
        "xy_tolerance_m": XY_TOLERANCE,
        "wall_normal_face_diagnostics": {
            "double_area_tolerance_m2": DOUBLE_AREA_TOLERANCE_M2,
            "policy": "Faces with negligible projection on the wall plane do not give a unique wall-normal depth. All submitted faces remain in geometry and oblique-ray grading.",
            "by_method": {
                method: {
                    k: sum(patch[method][k] for patch in face_checks.values())
                    for k in (
                        "triangles_total",
                        "skipped_by_projected_area",
                        "true_3d_degenerate",
                        "edge_on_with_positive_3d_area",
                        "skipped_total_3d_area_m2",
                    )
                }
                for method in methods
            },
            "patches_with_excluded_faces": {
                k: {m: r for m, r in by.items() if r["skipped_by_projected_area"]}
                for k, by in face_checks.items()
                if any(r["skipped_by_projected_area"] for r in by.values())
            },
        },
        "depth_units": "metres from fitted facade plane; positive inward",
        "scope": "Fold counts use patch-cell assignments. Overlapping views can measure the same physical space. This is the first independent cell-depth evaluation on these patches; earlier F36 measured quad positions. Both scan stations share survey registration.",
        "patches": rows,
        "omitted": omitted,
        "groups": {
            k: aggregate([r for r in rows if r["group"] == k])
            for k in sorted({r["group"] for r in rows})
        },
        "all_patch_assignments": aggregate(rows),
        "timing_s": {
            "load_and_verify_assets": assets_loaded - start,
            f"{label}_collection": collected - assets_loaded,
            "rays_metrics_and_reference_hash": perf_counter() - collected,
        },
    }
    if station == "scan3.ply":
        result["scope"] += " " + THIRD_STATION_SCOPE
    write_json(base / (label + "-grades.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region", choices=("courtyard", "facade"))
    parser.add_argument(
        "--root", type=Path, help="Contains per-region GLB/manifest folders"
    )
    parser.add_argument(
        "--compare",
        action="append",
        default=[],
        help="Additional control name for paired metrics",
    )
    parser.add_argument(
        "--station", choices=("scan2.ply", "scan3.ply"), default="scan2.ply"
    )
    args = parser.parse_args()
    report = run(args.region, args.root, args.compare, args.station)
    print(
        args.region,
        len(report["patches"]),
        report["all_patch_assignments"]["methods"]["full_flat"]["observed"],
    )
