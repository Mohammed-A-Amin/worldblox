"""Check the reopened outlines, height and supported area against a separate raw flight."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
import trimesh
from grade import station
from points import digest
from preview import INNER, METHODS, balanced, windows, xy

from worldblox.experiment import mesh_heights
from worldblox.export import write_json


def ground(points):
    values = points[(points[:, 1] >= 1.5) & (points[:, 3] == 2), 2]
    return float(np.quantile(values, 0.25)) if len(values) >= 2 else None


def outline(polygon, edge, along, halfwidth=0.001):
    """Largest normal coordinate over the intersection of actual projected triangles."""
    ray = shapely.LineString(xy(edge, [along, along], [-3.1, 3.1]))
    section = ray.buffer(halfwidth, cap_style="flat") if halfwidth else ray
    points = shapely.get_coordinates(polygon.intersection(section))
    if not len(points):
        return None
    return float(np.max((points - xy(edge, along, 0)) @ edge["outward"]))


def heights(obs, reference_edge, dz):
    _, across, z, cls, first, _ = obs.T
    top = np.median(z[(across <= -1.5) & (first == 1)])
    roof = (
        (first == 1)
        & (abs(z - top) <= 1.75)
        & (across >= INNER)
        & (across < reference_edge - 0.20)
    )
    cells = balanced(obs[roof], 0.50)
    cells[:, 2] -= dz
    floor = (cls == 2) & (across >= reference_edge + 0.20)
    floor_cells = balanced(obs[floor], 0.50)
    return cells, floor_cells


def surface_report(samples):
    if not len(samples):
        return {"observed": 0}
    data = np.array(samples)
    common = np.isfinite(data).all(axis=1)
    zero = np.isfinite(data[:, 0])
    result = {
        "observed": len(data),
        "common_intersections": int(common.sum()),
        "methods": {},
    }
    for j, name in enumerate(METHODS):
        hit = np.isfinite(data[:, j])
        loss = abs(data[common, j])
        gain_loss = abs(data[hit & ~zero, j])
        result["methods"][name] = {
            "intersections": int(hit.sum()),
            "lost_vs_zero": int((~hit & zero).sum()),
            "gained_vs_zero": int((hit & ~zero).sum()),
            "common_mae_m": float(loss.mean()) if len(loss) else None,
            "common_p90_m": float(np.quantile(loss, 0.9)) if len(loss) else None,
            "newly_covered_p90_m": float(np.quantile(gain_loss, 0.90))
            if len(gain_loss)
            else None,
        }
    return result


def evaluate_edge(edge, obs, primary, geometries, halfwidth):
    meshes = {m: scene.geometry.get(edge["id"]) for m, scene in geometries.items()}
    polys = {
        m: shapely.union_all(shapely.polygons(mesh.vertices[mesh.faces][:, :, [0, 2]]))
        for m, mesh in meshes.items()
        if mesh is not None
    }
    rows = []
    counts = Counter()
    points = []
    ground_xy = []
    survey = windows(obs, edge["length_m"], shift=1.5)
    source = windows(primary, edge["length_m"], shift=1.5)
    for (s, raw), (t, src) in zip(survey, source, strict=True):
        assert s == t
        counts["independent_stations"] += 1
        control = station(raw)
        if control["status"] != "roof_supported":
            counts[control["status"]] += 1
            continue
        truth = control["roof_edge_m"]
        counts["independent_contour_supported"] += 1
        measured = [
            outline(p, edge, s + 1.5, halfwidth)
            if (p := polys.get(m)) is not None
            else None
            for m in METHODS
        ]
        if all(z is not None for z in measured):
            rows.append([s + 1.5, truth, *measured])
        else:
            counts["missing_common_projected_outline"] += 1
        low, baseline = ground(raw), ground(src)
        if low is None or baseline is None or abs(low - baseline) > 0.75:
            counts["stable_local_ground_unavailable"] += 1
            continue
        cells, floors = heights(raw, truth, low - baseline)
        if len(cells):
            points.extend(np.column_stack([cells, truth - cells[:, 1]]))
        if len(floors):
            ground_xy.extend(floors[:, :2])
    results = {"counts": dict(counts), "outline_sites": rows}
    categorized = {}
    if len(points):
        data = np.asarray(points)
        locations = xy(edge, data[:, 0], data[:, 1])
        errors = np.column_stack(
            [
                mesh_heights(meshes[m], locations) - data[:, 2]
                if meshes[m] is not None
                else np.full(len(locations), np.nan)
                for m in METHODS
            ]
        )
        categorized["interior"] = errors[data[:, 3] >= 0.75]
        categorized["near_outline"] = errors[data[:, 3] < 0.75]
    false_hits = [0] * len(METHODS)
    if len(ground_xy):
        locations = xy(edge, *np.asarray(ground_xy).T)
        for j, m in enumerate(METHODS):
            if meshes[m] is not None:
                false_hits[j] = int(
                    np.isfinite(mesh_heights(meshes[m], locations)).sum()
                )
    results["registered_height"] = {
        k: surface_report(v) for k, v in categorized.items()
    }
    results["observed_exterior_ground_cells"] = len(ground_xy)
    results["geometry_over_ground_cells"] = dict(zip(METHODS, false_hits, strict=True))
    return results, categorized


def summarize(rows, samples):
    counts = sum((Counter(r["counts"]) for r in rows), Counter())
    edges = [r for r in rows if r["outline_sites"]]
    parents = {r["parent"] for r in edges}
    results = {
        "selected_edges": len(rows),
        "edges_with_common_outline": len(edges),
        "parents_with_common_outline": len(parents),
        "station_counts": dict(counts),
        "common_outline_sites": sum(len(r["outline_sites"]) for r in edges),
        "outline": {},
        "registered_height": {},
        "observed_exterior_ground_cells": sum(
            r["observed_exterior_ground_cells"] for r in rows
        ),
        "geometry_over_ground_cells": {
            n: sum(r["geometry_over_ground_cells"][n] for r in rows) for n in METHODS
        },
    }
    if edges:
        means = []
        absolute = []
        for r in edges:
            a = np.asarray(r["outline_sites"])
            errors = abs(a[:, 2:] - a[:, 1, None])
            means.append(errors.mean(axis=0))
            absolute.extend(errors)
        means, absolute = np.array(means), np.array(absolute)
        per_parent = np.array(
            [
                means[[r["parent"] == p for r in edges]].mean(axis=0)
                for p in sorted(parents)
            ]
        )
        for j, m in enumerate(METHODS):
            # Region-local float32 vertex roundoff reached 0.000064 m.
            difference = means[:, j] - means[:, 0]
            results["outline"][m] = {
                "equal_edge_mae_m": float(means[:, j].mean()),
                "equal_parent_mae_m": float(per_parent[:, j].mean()),
                "site_p90_abs_m": float(np.quantile(absolute[:, j], 0.9)),
                "edges_improved_by_over_025m": int((difference < -0.2501).sum()),
                "edges_worsened_by_over_025m": int((difference > 0.2501).sum()),
            }
    for layer in ("interior", "near_outline"):
        batches = [samples[r["id"]][layer] for r in rows if layer in samples[r["id"]]]
        results["registered_height"][layer] = surface_report(
            np.concatenate(batches) if batches else []
        )
    return results


def run(folder, output, target, halfwidth):
    record = json.loads((output / "run.json").read_bytes())
    source = json.loads((folder / "edges.json").read_bytes())
    paths = {m: output / (m + ".glb") for m in METHODS}
    if not all(digest(p) == record["outputs"][m]["sha256"] for m, p in paths.items()):
        raise ValueError("Physical preview changed")
    scenes = {
        m: trimesh.load(p, force="scene", process=False) for m, p in paths.items()
    }
    for label in ("primary_lidar", "evaluation_only_lidar"):
        if (
            digest(folder / (label + ".npz"))
            != source["flights"][label]["cropped_sha256"]
        ):
            raise ValueError("Changed flight crop")
    rows, samples = [], {}
    with (
        np.load(folder / "evaluation_only_lidar.npz") as ref,
        np.load(folder / "primary_lidar.npz") as src,
    ):
        for key, edge in source["features"].items():
            r, samples[key] = evaluate_edge(edge, ref[key], src[key], scenes, halfwidth)
            rows.append(
                {"id": key, "parent": edge["parent"], "zone": edge["zone"], **r}
            )
    zones = sorted({r["zone"] for r in rows})
    report = {
        "construction_and_mesh_audit": record,
        "outline_cross_section_halfwidth_m": halfwidth,
        "independent_flight": source["flights"]["evaluation_only_lidar"],
        "outline_site_column_order": ["along_m", "reference_offset_m", *METHODS],
        "all": summarize(rows, samples),
        "by_zone": {
            z: summarize([r for r in rows if r["zone"] == z], samples) for z in zones
        },
        "edges": rows,
    }
    write_json(target, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "output", "report"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--exact-line",
        action="store_true",
        help="Original zero-width endpoint sensitivity check",
    )
    args = p.parse_args()
    run(args.folder, args.output, args.report, 0.0 if args.exact_line else 0.001)
