"""Evaluate geometry at a fixed footprint and triangle budget on inferred crowns."""

import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import trimesh
from shapely import box

from worldblox.canopy import infer_survey_canopy
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import _prop, load_map
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers

METHODS = ("center", "disk_p90", "local_surface")


def fit(crown, xy, primary):
    variants = {name: crown.copy() for name in METHODS}
    if len(primary) < 8:
        return variants
    y = crown.vertices[:, 1]
    bottom, top = min(y), max(y)
    span = top - bottom
    scale = np.clip((np.quantile(primary, 0.9) - bottom) / span, 0.65, 1.35)
    variants["disk_p90"].vertices[:, 1] = bottom + (y - bottom) * scale
    # Preserve the lower half; a local median limits the influence of a high
    # return at the side of an overlapping canopy.
    residual = primary - mesh_heights(crown, xy)
    equator = (bottom + top) / 2
    for i in np.flatnonzero(y > equator):
        delta = xy - crown.vertices[i, [0, 2]]
        nearest = np.argsort(np.sum(delta**2, axis=1), kind="stable")[:6]
        adjustment = np.clip(np.median(residual[nearest]), -span / 4, span / 4)
        variants["local_surface"].vertices[i, 1] += (
            adjustment * (y[i] - equator) / (top - equator)
        )
    return variants


def prepare(region, cache):
    if region == "berkeley":
        grid = Grid()
        return grid, prepare_survey(grid, cache / "worldblox")
    adapter = run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "circulation-refinement/build_transfer.py"
        )
    )
    grid = Grid(adapter["BOUNDS"])
    return grid, adapter["survey_from_pair"](
        grid,
        cache / "worldblox/survey",
        "CA_AlamedaCo_2_2021",
        "ARRA-CA_SanFranCoast_2010",
    )


def region_run(region, cache, output):
    grid, survey = prepare(region, cache)
    buildings, scenery, sources = load_map(grid, cache / "osm")
    plants, report = infer_survey_canopy(grid, survey, buildings, scenery)
    area = box(0, 0, grid.width, grid.height)
    scenes = {name: trimesh.Scene() for name in METHODS}
    observations = {}
    rows = []
    for feature in plants.features:
        if not feature.id.startswith("survey-crown:"):
            continue
        x, z = feature.geometry.coords[0]
        radius = float(feature.tags["diameter_crown"]) / 2
        zone = "transfer"
        if region == "berkeley":
            column = int(x // grid.tile_size)
            zone = "west" if column < 5 else ("east" if column > 5 else "buffer")
        row = {"id": feature.id, "zone": zone}
        rows.append(row)
        if min(x, z, grid.width - x, grid.height - z) <= radius:
            row["status"] = "crosses_outer_boundary"
            continue
        meshes = dict(_prop(feature, area, survey))
        crown = meshes["foliage"]
        xy = raster_centers(
            (x - radius, z - radius, x + radius + 1e-8, z + radius + 1e-8),
            1,
            (0.5, 0.5),
        )
        xy = xy[np.isfinite(mesh_heights(crown, xy))]
        primary = survey.surface(*xy.T)
        ground = survey.ground(*xy.T)
        supported = np.isfinite(primary) & (primary >= ground + 2)
        for name, mesh in fit(crown, xy[supported], primary[supported]).items():
            scenes[name].add_geometry(mesh, node_name=feature.id, geom_name=feature.id)
            scenes[name].add_geometry(
                meshes["bark"],
                node_name=feature.id + "_trunk",
                geom_name=feature.id + "_trunk",
            )
        row.update(
            status="fitted" if supported.sum() >= 8 else "retained",
            primary_sites=int(supported.sum()),
        )
        observations[feature.id] = (xy, ground)

    assets = {}
    for name, scene in scenes.items():
        path = output / f"{region}-{name}.glb"
        path.write_bytes(scene.export(file_type="glb"))
        scenes[name] = trimesh.load(path, force="scene", process=False)
        assets[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for row in rows:
        key = row["id"]
        if key not in observations:
            continue
        xy, ground = observations[key]
        older = survey.reference_surface(*xy.T)
        red = survey.color(*xy.T)[:, 0].astype(float)
        nir = survey.nir(*xy.T).astype(float)
        tall = np.isfinite(older) & (older >= ground + 2)
        green = (nir + red > 0) & ((nir - red) >= 0.35 * (nir + red))
        base = scenes["center"].geometry[key]
        truth = {
            sample: flag
            for sample, flag in (("older", tall), ("older_green", tall & green))
        }
        cover = np.isfinite(mesh_heights(base, xy))
        for group, flag in truth.items():
            row[group] = {"cells": int((flag & cover).sum()), "mean_absolute_m": {}}
        for name, scene in scenes.items():
            mesh = scene.geometry[key]
            trunk = scene.geometry[key + "_trunk"]
            base_trunk = scenes["center"].geometry[key + "_trunk"]
            if not (
                np.array_equal(base.faces, mesh.faces)
                and np.array_equal(base.vertices[:, [0, 2]], mesh.vertices[:, [0, 2]])
                and np.array_equal(trunk.faces, base_trunk.faces)
                and np.array_equal(trunk.vertices, base_trunk.vertices)
                and mesh.is_volume
            ):
                raise ValueError(f"Geometry contract failed for {name} {key}")
            actual = mesh_heights(mesh, xy)
            if not np.array_equal(cover, np.isfinite(actual)):
                raise ValueError("A variant changed ray coverage")
            for group, flag in truth.items():
                selected = cover & flag
                if selected.any():
                    row[group]["mean_absolute_m"][name] = float(
                        np.mean(np.abs(actual[selected] - older[selected]))
                    )
    summary = {}
    for zone in sorted({r["zone"] for r in rows}):
        split = [r for r in rows if r["zone"] == zone]
        summary[zone] = {
            "accepted": len(split),
            "fitted": sum(r["status"] == "fitted" for r in split),
        }
        for group in ("older", "older_green"):
            evaluated = [
                r[group] for r in split if r.get(group, {}).get("cells", 0) >= 4
            ]
            summary[zone][group] = {
                "crowns": len(evaluated),
                "cells": sum(e["cells"] for e in evaluated),
                "mean_per_crown_absolute_m": {
                    m: float(np.mean([e["mean_absolute_m"][m] for e in evaluated]))
                    for m in METHODS
                }
                if evaluated
                else {},
            }
    return {
        "region": region,
        "bounds_wsen": grid.bounds,
        "sources": sources["responses_sha256"],
        "survey": {
            k: survey.provenance[k].get(
                "snapshot_manifest_sha256", survey.provenance[k].get("sha256")
            )
            for k in ("primary_lidar", "evaluation_only_lidar", "naip")
        },
        "eligible_peaks": report["eligible_peaks"],
        "gltf_sha256": assets,
        "summary": summary,
        "records": rows,
        "triangles_per_variant": {
            m: sum(len(g.faces) for g in s.geometry.values()) for m, s in scenes.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region", choices=("berkeley", "oakland"))
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--assets", type=Path, default=Path("build/crown-fitting"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.assets.mkdir(exist_ok=True, parents=True)
    result = region_run(args.region, args.cache, args.assets)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))
