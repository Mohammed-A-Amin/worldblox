import base64
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np
import shapely

from audit_native_routes import GROUND, PAVING, SURVEYED_PAVING, CAMPBELL_FRAGMENT, sample_routes, tile_surfaces
from benchmark_native import once, read
from merge_checked_native import field, group_bytes, open_mapping
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import _stair_count, load_map
from worldblox.survey import prepare_survey

OUT = Path(__file__).resolve().parent
V19 = OUT.parents[1] / "ground-photo-campus-v19-verified"
PLACE = once(V19)
EXPECTED = "b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288"
WAYS = ("w1341433073", "w314733753")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def finite(value):
    return round(float(value), 6) if np.isfinite(value) else None


def surfaces(place, xy, origin, grid):
    needed = {tile.key for tile in grid.tiles()
              if shapely.intersects(tile.polygon, shapely.points(xy)).any()}
    levels = {}
    with open_mapping(place) as source:
        _, _, payload = field(source, "manifest")
        scale = payload["metersPerStud"]
        for mesh in payload["meshes"]:
            node = mesh["node"].removeprefix("Collision-")
            tile, name = node[:7], node[8:]
            if not mesh.get("walkable"):
                continue
            if GROUND.fullmatch(name):
                category = "terrain"
            elif PAVING.search("_" + CAMPBELL_FRAGMENT.sub("", name)) or SURVEYED_PAVING.fullmatch(name):
                category = "route"
            else:
                continue
            # The audited catalog admits patched parts crossing tile boundaries.
            if tile not in needed and not SURVEYED_PAVING.fullmatch(name):
                continue
            key = mesh["key"]
            packed = group_bytes(source, "Geometry", key)
            blob = base64.b64decode(b"".join(re.findall(rb'<string name="Value">([^<]+)</string>', packed)), validate=True)
            body = tile_surfaces([mesh], {key: blob}, origin, scale)
            bounds = body.bounds[:, [0, 2]]
            use = ((xy >= bounds[0]) & (xy <= bounds[1])).all(axis=1)
            if not use.any():
                continue
            heights = mesh_heights(body, xy[use])
            if not np.isfinite(heights).any():
                continue
            levels[mesh["node"], mesh["chunk"], category] = full = np.full(len(xy), np.nan)
            full[use] = heights
    return levels


def main():
    assert digest(PLACE) == EXPECTED
    manifest = read(V19 / "Rebuilt/geometry/manifest.json")
    sources = read(V19 / "Rebuilt/geometry/sources.json")
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    _, scenery, snapshot = load_map(grid, Path(".cache/osm"), building_passages=True)
    assert snapshot["responses_sha256"] == sources["map"]["responses_sha256"]
    routes, all_xy = sample_routes(scenery)
    xy_list, labels, footprints = [], [], {}
    start = 0
    for feature, n in routes:
        if feature.id in WAYS:
            xy_list.extend(all_xy[start:start+n])
            labels.extend([feature.id]*n)
            footprints[feature.id] = feature
        start += n
    xy = np.asarray(xy_list)
    lo, hi = xy.min(axis=0)-4, xy.max(axis=0)+4
    survey = prepare_survey(grid, Path(".cache/worldblox"), source="alameda", imagery=False)
    for key in ("primary_lidar", "evaluation_only_lidar"):
        assert survey.provenance[key]["snapshot_manifest_sha256"] == sources["survey"][key]["snapshot_manifest_sha256"]
    cell_xy, _ = survey.ground_observations((*lo, *hi))
    cell_way = []
    for point in shapely.points(cell_xy):
        cell_way.append([way for way, feature in footprints.items() if feature.geometry.covers(point)])
    use = np.asarray([bool(way) for way in cell_way])
    selected_ways = [ways for ways in cell_way if ways]
    combined = np.vstack([xy, cell_xy[use]])
    lv = surfaces(PLACE, combined, origin, grid)
    rows = []
    for i, point in enumerate(combined):
        way = [labels[i]] if i < len(xy) else selected_ways[i-len(xy)]
        hits = [{"node": node, "chunk": chunk, "category": category, "elevation_m": finite(height[i])}
                for (node, chunk, category), height in lv.items() if np.isfinite(height[i])]
        rows.append({
            "way": way, "east_south_m": point.tolist(), "packed_hits": hits,
            "ground_2021_m": finite(survey.observed_ground(*point)),
            "ground_2018_m": finite(survey.reference_ground(*point)),
            "surface_2021_m": finite(survey.surface(*point)),
            "surface_2018_m": finite(survey.reference_surface(*point)),
            "other_mapped_route_footprints": sorted({
                f.id for f in scenery.features
                if f.kind in {"bridge", "steps", "road", "area"} and f.id not in way
                and f.material not in {"grass", "water"}
                and f.geometry.covers(shapely.Point(point))
            }),
        })
    evidence = {"baseline_sha256": EXPECTED, "origin_east_up_south_m": origin.tolist(),
                "ways": {way: footprints[way].tags for way in WAYS},
                "source_tread_counts": {way: _stair_count(footprints[way]) for way in WAYS},
                "centerline": rows[:len(xy)], "footprint_ground_cells": rows[len(xy):],
                "survey": {key: sources["survey"][key] for key in ("primary_lidar", "evaluation_only_lidar")}}
    (OUT / "observation.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
