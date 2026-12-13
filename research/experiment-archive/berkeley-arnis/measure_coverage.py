"""Measure coverage from the native Arnis manifest and Worldblox manifests."""
import base64
from collections import Counter
import json
from pathlib import Path
import sys

import ijson
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

arnis, world, output = map(Path, sys.argv[1:])
world_manifest = json.loads((world / "manifest.json").read_text())
world_coverage = json.loads((world / "coverage.json").read_text())
world_source = json.loads((world / "sources.json").read_text())
nodes = Counter()
ids = {}
tiles = set()
lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
shell_faces = 0

with arnis.open("rb") as f:
    meta = next(ijson.items(f, "meta", use_float=True))
scale, chunk_size = meta["metersPerStud"], meta["chunkSizeStuds"]
w, s, e, n = (meta["bbox"][key] for key in ("minLon", "minLat", "maxLon", "maxLat"))
assert [w, s, e, n] == world_manifest["bounds_wsen"]
assert scale == world_manifest["meters_per_stud"]
radius = 6378137
merc = lambda lat: np.log(np.tan(np.pi / 4 + np.deg2rad(lat) / 2))
cx = np.deg2rad(e - w) * radius / scale / 2
cz_north, cz_south = ((merc((s+n)/2) - merc(lat)) * radius / scale for lat in (n, s))
selection = box(-cx, cz_north, cx, cz_south)
with arnis.open("rb") as f:
    for chunk in ijson.items(f, "chunks.item", use_float=True):
        origin = np.array([chunk["originStuds"][axis] for axis in "xyz"])
        nodes["chunks"] += 1
        if terrain := chunk.get("terrain"):
            x, _, z = origin
            tiles.add((int(x), int(z)))
            vertices = np.frombuffer(base64.b64decode(terrain["terrainMesh"]["verticesB64"]), "<f4").reshape(-1, 3) + origin
            lo = np.minimum(lo, vertices.min(axis=0))
            hi = np.maximum(hi, vertices.max(axis=0))
        for layer in ("roads", "rails", "buildings", "water", "props", "landuse", "barriers"):
            rows = chunk.get(layer, [])
            nodes[layer] += len(rows)
            ids.setdefault(layer, set()).update(row["id"] for row in rows)
            if layer == "buildings":
                shell_faces += sum(row["shellMesh"]["triangleCount"] for row in rows)
            if layer == "props":
                nodes["tree_props"] += sum(row["kind"] == "tree" for row in rows)
terrain_tiles = unary_union([box(x, z, x+chunk_size, z+chunk_size) for x, z in tiles])
missing = []
for x in range(int(np.floor(-cx / chunk_size)) * chunk_size, int(cx), chunk_size):
    for z in range(int(np.floor(cz_north / chunk_size)) * chunk_size, int(cz_south), chunk_size):
        if (x, z) not in tiles:
            footprint = box(x, z, x+chunk_size, z+chunk_size)
            if footprint.intersection(selection).area > 0:
                missing.append([x // chunk_size, z // chunk_size])
w_width, w_depth = world_manifest["width_m"], world_manifest["height_m"]
assert nodes["chunks"] == len(tiles) == 437 and len(ids["buildings"]) == 384
report = {
    "bounds_wsen": [w, s, e, n], "meters_per_stud": scale,
    "arnis": {
        "projection": "Web Mercator",
        "native_selection_dimensions_studs": [2*cx, cz_south-cz_north],
        "native_selection_dimensions_m_scaled": [2*cx*scale, (cz_south-cz_north)*scale],
        "terrain_mesh_dimensions_xyz_studs": (hi-lo).tolist(),
        "nominal_terrain_chunk_coverage_fraction_in_selection": terrain_tiles.intersection(selection).area / selection.area,
        "missing_intersecting_chunk_xy": missing,
        "records": dict(nodes),
        "unique_ids_by_layer": {key: len(value) for key, value in ids.items()},
        "shell_triangles": shell_faces,
    },
    "worldblox": {
        "projection": "Local WGS84 metric grid",
        "selection_dimensions_studs": [w_width/scale, w_depth/scale],
        "selection_dimensions_m": [w_width, w_depth],
        "terrain_tiles": len(world_manifest["tiles"]),
        "building_features": len(world_manifest["features"]),
        "evidence_cells": world_coverage["totals"],
        "parsed_map_scenery_counts": world_source["map"]["scenery_counts"],
    },
}
output.write_text(json.dumps(report, indent=2) + "\n")
