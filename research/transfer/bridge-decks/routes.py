"""Walk the mapped approach bends and bridge centerline in the exported scene."""

import sys, json, re
from pathlib import Path
import numpy as np
import trimesh
from shapely.geometry import LineString, Point
from shapely.ops import substring
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights


def run(before, after):
    manifest = json.loads((after / "manifest.json").read_bytes())
    src = json.loads((after / "sources.json").read_bytes())["map"]
    g = Grid(manifest["bounds_wsen"])
    _, s, _ = load_map(g, Path(".cache/osm"))
    features = {f.id: f for f in s.features}
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    scenes = [
        trimesh.load_scene(p / "campus.glb", process=False) for p in (before, after)
    ]
    out = []
    for fid, record in src["survey_bridge_trial"].items():
        f = features[fid]
        line = f.centerline
        approaches = [features[k] for k in record["approach_ways"]]
        parts = []
        for end in (line.coords[0], line.coords[-1]):
            matches = []
            for way in approaches:
                l = way.centerline
                if Point(end).distance(Point(l.coords[0])) < 0.001:
                    matches.append(l)
                elif Point(end).distance(Point(l.coords[-1])) < 0.001:
                    matches.append(l.reverse())
            if len(matches) != 1:
                break
            parts.append(substring(matches[0], 0, min(3, matches[0].length)))
        if len(parts) != 2:
            continue
        route = LineString(
            [*parts[0].coords[::-1], *line.coords[1:], *parts[1].coords[1:]]
        )
        ds = np.linspace(0.05, route.length - 0.05, 1 + int(route.length / 0.2))
        centers = np.array([route.interpolate(v).coords[0] for v in ds])
        axis = np.gradient(centers, axis=0)
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        cross = axis[:, ::-1] * [-1, 1]
        half_lane = 0.30 * min(
            v.geometry.area / v.centerline.length for v in [f, *approaches]
        )
        tiles = {
            t.key
            for t in g.tiles()
            if t.polygon.intersects(route.buffer(half_lane + 2))
        }
        result = dict(
            feature=fid,
            approaches=record["approach_ways"],
            offset_m=half_lane,
            samples_per_lane=len(ds),
            packages=[],
        )
        for scene in scenes:
            nodes = [
                n
                for n in scene.graph.nodes_geometry
                if n[:7] in tiles
                and re.search(
                    r"_(ground|(pavers|asphalt|wood|gravel|concrete|brick)_\d+)$", n
                )
            ]
            floor = _world_mesh(scene, nodes, origin)
            lanes = []
            for offset in (-half_lane, 0, half_lane):
                z = mesh_heights(floor, centers + cross * offset)
                d = abs(np.diff(z))
                lanes.append(
                    dict(
                        covered=int(np.isfinite(z).sum()),
                        largest_step_m=float(np.nanmax(d)),
                        steps_above15cm=int(sum(d > 0.15)),
                    )
                )
            result["packages"].append(lanes)
        out.append(result)
    return out


if __name__ == "__main__":
    print(json.dumps(run(*map(Path, sys.argv[1:])), indent=2))
