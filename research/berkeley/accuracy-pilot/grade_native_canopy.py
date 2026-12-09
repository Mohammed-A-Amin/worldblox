"""Grade native Berkeley tree meshes against older survey and packed route surfaces."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
import trimesh

from benchmark_native import geometry_columns, load_place, once, read
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import POINT_PROPS, load_map
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers


def packed_mesh(folder, prefixes, ground_tiles=()):
    origin_file = folder / "Rebuilt/geometry/manifest.json"
    origin = np.asarray(read(origin_file)["assembled_origin_east_up_south_m"])
    payload, _, blobs, _, _ = load_place(once(folder))
    parts = {p: [] for p in prefixes}
    for info in payload["meshes"]:
        name = info["node"]
        fields = name.split("_")
        kind = fields[2] if len(fields) > 2 and not name.startswith("Collision-") else None
        if kind not in prefixes:
            continue
        if kind != "foliage" and (not info.get("walkable") or name[:7] not in ground_tiles):
            continue
        raw = geometry_columns(info, blobs[info["key"]])[0]
        triangles = (raw + info["center"]) * payload["metersPerStud"] + origin
        vertex, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
        parts[kind].append(trimesh.Trimesh(vertices=vertex, faces=faces.reshape(-1, 3), process=False))
    meshes = {kind: trimesh.util.concatenate(items) for kind, items in parts.items() if items}
    return meshes, {kind: len(items) for kind, items in parts.items()}


def old_reference(survey, xy):
    a = survey.reference_surface(*xy.T)
    b = survey.reference_ground(*xy.T)
    finite = np.isfinite(a) & np.isfinite(b)
    color = survey.color(*xy.T)[:, 0].astype(float)
    nir = np.asarray(survey.nir(*xy.T), dtype=float)
    green = (nir + color > 0) & (nir-color >= .30*(nir+color))
    return a, finite, green, a-b


def grade(baseline, candidate, cache):
    source = candidate / "Rebuilt/geometry"
    grid = Grid(read(source / "manifest.json")["bounds_wsen"])
    _, scenery, observed_map = load_map(grid, cache / "osm", building_passages=True)
    original_map = read(baseline / "Rebuilt/geometry/sources.json")["map"]
    candidate_map = read(source / "sources.json")["map"]
    if not (observed_map["responses_sha256"] == original_map["responses_sha256"] == candidate_map["responses_sha256"]):
        raise ValueError("Tree grading requires the pinned OpenStreetMap snapshot")
    trees = [f.geometry.coords[0] for f in scenery.features if f.kind == "tree"]
    paths = shapely.union_all([f.geometry for f in scenery.features
                               if f.kind == "road" and f.tags.get("highway") in {"footway", "path", "pedestrian"}])
    accepted = read(candidate / "survey-canopy.json")["accepted"]
    if not accepted:
        raise ValueError("Candidate contains no accepted survey crowns")
    nuclei = [row["east_south_m"] for row in accepted]
    # Hold out the 2018–19 flight. Report support only on the exact frozen sampling lattice.
    regions = [shapely.Point(row["east_south_m"]).buffer(row["radius_m"]) for row in accepted]
    xy = np.unique(np.concatenate([
        p[shapely.intersects_xy(region, *p.T)] for region in regions
        if len(p := raster_centers(region.bounds, 1, (.5, .5)))
    ]), axis=0)
    before, before_count = packed_mesh(baseline, {"foliage"})
    walking = {"ground", "concrete", "pavers", "asphalt", "gravel", "brick", "wood", "wood-deck"}
    walks = xy[shapely.intersects_xy(paths, *xy.T)]
    where = shapely.points(walks)
    ground_tiles = {tile.key for tile in grid.tiles() if shapely.intersects(where, tile.polygon).any()}
    after, after_count = packed_mesh(candidate, {"foliage", *walking}, ground_tiles)
    a = mesh_heights(before["foliage"], xy)
    b = mesh_heights(after["foliage"], xy)
    new = ~np.isfinite(a) & np.isfinite(b)
    survey = prepare_survey(grid, cache / "worldblox", source="alameda", imagery=True)
    held, paired, green, height = old_reference(survey, xy)
    corroborated = new & paired & green & (height > 3.)
    mapped_before = mesh_heights(before["foliage"], np.asarray(trees))
    mapped_after = mesh_heights(after["foliage"], np.asarray(trees))

    visible = mesh_heights(after["foliage"], walks)
    was_visible = mesh_heights(before["foliage"], walks)
    floor_parts = [after[k] for k in walking if k in after]
    floor = mesh_heights(trimesh.util.concatenate(floor_parts), walks) if floor_parts else np.full(len(walks), np.nan)
    under = after["foliage"].copy()
    under.vertices[:, 1] *= -1
    under.invert()
    low = -mesh_heights(under, walks)
    height_above_path = low - floor
    over = np.isfinite(visible) & ~np.isfinite(was_visible) & np.isfinite(height_above_path)
    return {
        "mapped_scenery_input_counts_match": original_map["scenery_counts"] == candidate_map["scenery_counts"],
        "source_mapped_props_by_type": dict(Counter(f.kind for f in scenery.features if f.kind in POINT_PROPS)),
        "packed_foliage_chunks": [before_count.get("foliage", 0), after_count.get("foliage", 0)],
        "mapped_crown_centers": len(trees),
        "mapped_crown_center_hits": [int(np.isfinite(mapped_before).sum()), int(np.isfinite(mapped_after).sum())],
        "lost_mapped_crown_center_hits": int((np.isfinite(mapped_before) & ~np.isfinite(mapped_after)).sum()),
        "survey_crowns": len(accepted),
        "accepted_centers_with_packed_geometry": int(np.isfinite(mesh_heights(after["foliage"], np.asarray(nuclei))).sum()),
        "crown_cells_sampled": len(xy), "new_packed_crown_cells": int(new.sum()),
        "new_cells_with_older_reference": int((new & paired).sum()),
        "new_cells_with_older_tall_returns_and_NIR_support": int(corroborated.sum()),
        "supported_new_cells_median_top_error_m": (
            float(np.median(abs(b[corroborated] - held[corroborated]))) if corroborated.any() else None
        ),
        "packed_walk_samples_with_new_overhead_foliage": int(over.sum()),
        "minimum_new_crown_clearance_above_packed_walk_m": (
            float(height_above_path[over].min()) if over.any() else None
        ),
        "new_walk_overhang_samples_below_2_5_m": int((over & (height_above_path < 2.5)).sum()),
        "notes": "Older LiDAR supplies the height comparison. NIR checks whether a return likely represents vegetation. Projected route probes check only new overhead foliage at the tested points.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    write_json(args.output, grade(args.baseline, args.candidate, args.cache))
