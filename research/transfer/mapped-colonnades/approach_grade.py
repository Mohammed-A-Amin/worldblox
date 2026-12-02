"""Trace outdoor circulation around a generated gallery end against two surveys."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Point

from returns_fit import extract
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def trace(folder, reference):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"])
    _, scenery, sources = load_map(grid, Path(".cache/osm"), building_passages=True)
    pinned = json.loads((folder / "sources.json").read_bytes())
    assert sources["responses_sha256"] == pinned["map"]["responses_sha256"]
    scene = trimesh.load_scene(folder / "campus.glb", process=False)
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    profiles = [piece["mapped_colonnade"] for f in manifest["features"]
                for piece in f["pieces"] if "mapped_colonnade" in piece]
    results = []
    for profile in profiles:
        route = next(f for f in scenery.features if f.id == profile["way"])
        for endpoint in (0, -1):
            center = Point(route.centerline.coords[endpoint])
            paths = []
            locations = []
            for f in scenery.features:
                if f.kind not in ("steps", "road") or f.id == route.id or f.geometry.distance(center) > 6:
                    continue
                line = f.centerline
                for station in np.linspace(0, line.length, int(np.ceil(line.length / .5)) + 1):
                    point = line.interpolate(station)
                    if point.distance(center) <= 9:
                        paths.append(dict(way=f.id, kind=f.kind, station_m=round(float(station), 3)))
                        locations.append(point.coords[0])
            if not locations:
                continue
            xy = np.array(locations)
            heights = np.full(len(xy), np.nan)
            for node in scene.graph.nodes_geometry:
                if node.rsplit("_", 2)[-2] not in {"concrete", "pavers", "brick", "gravel", "asphalt"} and not node.endswith("_ground"):
                    continue
                mesh = _world_mesh(scene, [node], origin)
                lo, hi = mesh.bounds[:, [0, 2]]
                mask = ((xy >= lo) & (xy <= hi)).all(axis=1)
                if mask.any():
                    heights[mask] = np.fmax(heights[mask], mesh_heights(mesh, xy[mask]))
            for record, h in zip(paths, heights):
                record["paving_or_ground_m"] = round(float(h), 3) if np.isfinite(h) else None
            for survey in reference:
                cloud = extract(grid, center.buffer(11), survey, classes=(0, 1, 2, 6))
                tree = cKDTree(cloud[:, :2])
                for record, indices in zip(paths, tree.query_ball_point(xy, .7)):
                    z = cloud[indices, 2]
                    z = z[abs(z - profile["floor_m"]) < 3]
                    record[survey] = dict(count=len(z), median_m=round(float(np.median(z)), 3) if len(z) else None)
            results.append(dict(gallery=route.id, endpoint=endpoint, samples=paths))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("surveys", nargs=2)
    args = parser.parse_args()
    args.output.write_text(json.dumps(trace(args.export, args.surveys), indent=2) + "\n")
