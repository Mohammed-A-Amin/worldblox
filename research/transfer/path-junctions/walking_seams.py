"""Measure near-instantaneous surface jumps across connected outdoor footways."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import numpy as np
import shapely
import trimesh

from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def screen(package):
    manifest = json.loads((package / "manifest.json").read_text())
    grid = Grid(manifest["bounds_wsen"])
    _, scenery, source = load_map(grid, Path(".cache/osm"))
    assert source["responses_sha256"] == json.loads((package / "sources.json").read_text())["map"]["responses_sha256"]
    ends = defaultdict(list)
    for feature in scenery.features:
        tags, line = feature.tags, feature.centerline
        if feature.kind != "road" or tags.get("highway") not in {"footway", "path", "pedestrian"}:
            continue
        if line is None or line.length < 1 or tags.get("level", "0") != "0" or tags.get("indoor") == "yes":
            continue
        if any(tags.get(key, "no") != "no" for key in ("bridge", "tunnel")) or tags.get("layer", "0") != "0":
            continue
        for i in (0, -1):
            joint = line.coords[i]
            next_point = line.interpolate(.3 if i == 0 else line.length - .3)
            vector = np.array(next_point.coords[0]) - joint
            if np.linalg.norm(vector) > .2:
                ends[joint].append((feature, vector / np.linalg.norm(vector)))
    rows, sites = [], []
    for joint, branches in ends.items():
        for (first, a), (second, b) in combinations(branches, 2):
            if first.id == second.id or a @ b > -.5:
                continue
            direction = b - a
            cross = direction[::-1] * [-1, 1] / np.linalg.norm(direction)
            offset = min(.35, *(f.geometry.area / f.centerline.length * .2 for f in (first, second)))
            xy = np.array([joint + lane * cross + v * dist for lane in (-offset, 0, offset)
                           for dist in (.02, .10) for v in (a, b)])
            if shapely.intersects_xy(grid.polygon, *xy.T).all():
                rows.append(dict(ways=[first.id, second.id], joint=joint))
                sites.append(xy)
    xy = np.concatenate(sites)
    heights = np.full(len(xy), np.nan)
    scene = trimesh.load_scene(package / "campus.glb", process=False)
    for tile in grid.tiles():
        ids = np.flatnonzero(shapely.intersects_xy(tile.polygon, *xy.T))
        if len(ids):
            nodes = [n for n in scene.graph.nodes_geometry if n.startswith(tile.key + "_") and
                     re.search(r"_(ground|(grass|pavers|asphalt|wood|gravel|concrete|brick|stone)_\d+)$", n)]
            heights[ids] = np.fmax(heights[ids], mesh_heights(_world_mesh(scene, nodes, manifest["assembled_origin_east_up_south_m"]), xy[ids]))
    for row, h in zip(rows, heights.reshape(-1, 3, 2, 2), strict=True):
        row["jumps_m"] = np.diff(h, axis=-1).squeeze(-1).round(4).tolist() if np.isfinite(h).all() else None
    return rows


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(screen(Path(sys.argv[1])), allow_nan=False) + "\n")
