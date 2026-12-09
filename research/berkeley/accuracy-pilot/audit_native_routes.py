"""Inventory mapped route coverage in the packed Berkeley MeshPart geometry."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np
import shapely
import trimesh

from benchmark_native import geometry_columns, load_place, once, read
from grade_native_crossings import PAVING
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map

STRIDE_M = 2.
ROUTE_KINDS = {"road", "steps", "bridge"}
TILE_PREFIX = re.compile(r"^r\d+_c\d+_")
GROUND = re.compile(r"^(?:ground(?:_.*)?|.*_approach_ground)$")
SURVEYED_PAVING = re.compile(
    r"^surveyed_asphalt_corner$|"
    r"^chemistry_v17_(?:elevated_paving|lower_approach|.*landing|.*_tread_\d+)$|"
    r"^dwinelle_east_plaza_(?:upper_landing|middle_terrace|lower_apron|(?:upper|lower)_tread_\d+)$|"
    r"^valley_south_stone_steps$|^zellerbach_south_access_concrete$"
)
CAMPBELL_FRAGMENT = re.compile(r"_campbell_fragment_\d+$")


def sample_routes(scenery):
    """Sample each mapped piece at a fixed interval and retain its source identity."""
    routes, all_points = [], []
    interior = scenery.bounds.buffer(-1)
    for f in sorted(scenery.features, key=lambda item: item.id):
        if f.kind not in ROUTE_KINDS or f.centerline is None:
            continue
        coords = []
        for line in shapely.get_parts(f.centerline.intersection(interior)):
            if line.geom_type != "LineString" or line.length <= .1:
                continue
            stations = np.arange(STRIDE_M/2, line.length, STRIDE_M)
            if not len(stations):
                stations = np.array([line.length/2])
            coords.append(shapely.get_coordinates(shapely.line_interpolate_point(line, stations)))
        if coords:
            points = np.concatenate(coords)
            routes.append((f, len(points)))
            all_points.extend(points)
    return routes, np.asarray(all_points)


def furniture_free_geometry(payload, blobs, origin, tile_index):
    layers = defaultdict(lambda: defaultdict(list))
    for info in payload["meshes"]:
        if not info.get("walkable"):
            continue
        name = TILE_PREFIX.sub("", info["node"].removeprefix("Collision-"))
        if GROUND.fullmatch(name):
            category = "ground"
        elif PAVING.search("_" + CAMPBELL_FRAGMENT.sub("", name)) or SURVEYED_PAVING.fullmatch(name):
            category = "route"
        else:
            continue
        # Edited meshes can span beyond the tile encoded in their scene node.
        # The first packed table holds XYZ bounds before face indices are applied.
        vertices = np.frombuffer(blobs[info["key"]], "<f4", count=info["counts"][0]*3).reshape(-1, 3)
        vertices = vertices[:, [0, 2]].astype(float) * payload["metersPerStud"]
        vertices += np.asarray(info["center"])[[0, 2]] * payload["metersPerStud"] + origin[[0, 2]]
        minimum, maximum = vertices.min(axis=0), vertices.max(axis=0)
        for i in tile_index.query(shapely.box(*minimum, *maximum)):
            layers[i][category].append(info)
    return layers


def tile_surfaces(info, blobs, origin, scale):
    parts = []
    for mesh in info:
        triangles = (geometry_columns(mesh, blobs[mesh["key"]])[0] + mesh["center"]) * scale + origin
        points = triangles.reshape(-1, 3)
        faces = np.arange(len(points)).reshape(-1, 3)
        parts.append(trimesh.Trimesh(vertices=points, faces=faces, process=False))
    return trimesh.util.concatenate(parts) if parts else None


def read_levels(grid, xy, folder):
    manifest = read(folder / "Rebuilt/geometry/manifest.json")
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    payload, _, blobs, _, _ = load_place(once(folder))
    tile_index = shapely.STRtree([tile.polygon for tile in grid.tiles()])
    catalog = furniture_free_geometry(payload, blobs, origin, tile_index)
    point_ids, tile_ids = tile_index.query(shapely.points(xy), predicate="intersects")
    result = {category: np.full(len(xy), np.nan) for category in ("ground", "route")}
    for i in range(len(tile_index.geometries)):
        ids = point_ids[tile_ids == i]
        if not len(ids):
            continue
        for category, levels in result.items():
            body = tile_surfaces(catalog[i][category], blobs, origin, payload["metersPerStud"])
            if body is not None:
                levels[ids] = np.fmax(levels[ids], mesh_heights(body, xy[ids]))
    return result


def audit(folder, cache):
    geometry = folder / "Rebuilt/geometry"
    grid = Grid(read(geometry / "manifest.json")["bounds_wsen"])
    source_map = read(geometry / "sources.json")["map"]
    _, scenery, frozen = load_map(grid, cache / "osm", building_passages=True)
    if source_map["responses_sha256"] != frozen["responses_sha256"]:
        raise ValueError("Route audit requires the generation map snapshot")
    routes, xy = sample_routes(scenery)
    levels = read_levels(grid, xy, folder)
    delta = levels["route"] - levels["ground"]
    stats, totals, ledger = defaultdict(Counter), Counter(), []
    start = 0
    for f, count in routes:
        sl = slice(start, start + count)
        differences = delta[sl]
        measures = {
            "positions": count,
            "walkable_surface_hits": int(np.isfinite(levels["route"][sl]).sum()),
            "terrain_hits": int(np.isfinite(levels["ground"][sl]).sum()),
            "buried_over_2cm": int((differences < -.02).sum()),
        }
        ledger.append({"way": f.id, "kind": f.kind, "highway": f.tags.get("highway"), "name": f.tags.get("name"),
                       "length_m": f.centerline.length,
                       "grade_tags": {key: f.tags[key] for key in ("layer", "level", "bridge", "tunnel", "covered")
                                      if key in f.tags}, **measures})
        stats[f.kind].update(measures)
        totals.update(measures)
        start += count
    return {
        "packed_place": str(once(folder)),
        "station_interval_m": STRIDE_M,
        "mapped_route_ways_examined": len(routes),
        "by_kind": dict(stats),
        "totals": dict(totals),
        "routes": ledger,
        "method": "Vertical projections on marked walkable MeshParts from pinned map centerlines. "
                  "Overlapping paths may share a surface. Unpacked, elevated and inferred passage levels require separate evidence.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    write_json(args.output, audit(args.folder, args.cache))
