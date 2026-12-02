"""Compare the two actual campus exports at earlier-flight roof and ground samples."""

import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.buildings import prepare_building
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def main():
    root = Path("build/global-bbox-source-audit")
    old, new = [root / ("berkeley-" + n) for n in ("build", "roof-levels")]
    m = json.loads((old / "manifest.json").read_bytes())
    grid = Grid(m["bounds_wsen"])
    origin = np.array(m["assembled_origin_east_up_south_m"])
    surveys = [
        prepare_survey(grid, Path(".cache/worldblox"), source=k)
        for k in ("global", "alameda")
    ]
    scenes = [
        trimesh.load(p / "campus.glb", force="scene", process=False) for p in (old, new)
    ]
    features, scenery, _ = load_map(grid, Path(".cache/osm"))
    cases = []
    for fid, poly, tags in features:
        if tags.get("roof:levels") != "1" or not grid.polygon.intersects(poly):
            continue
        clipped = poly.intersection(grid.polygon)
        if clipped.geom_type != "Polygon" or clipped.area < 1:
            continue
        w, n, e, s = clipped.bounds
        x, z = np.meshgrid(np.arange(np.ceil(w), e, 1), np.arange(np.ceil(n), s, 1))
        mask = shapely.contains_xy(clipped.buffer(-1), x, z)
        xy = np.column_stack((x[mask], z[mask]))
        if not len(xy):
            continue
        b = prepare_building(clipped, tags, surveys[0])
        ref = surveys[1].reference_surface(*xy.T) - surveys[1].reference_ground(*xy.T)
        predictions = []
        for scene in scenes:
            nodes = [
                k
                for k in scene.graph.nodes_geometry
                if "_" + fid + "_" in k and k.endswith("_building")
            ]
            if len(nodes) != 1:
                break
            mat, key = scene.graph[nodes[0]]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(mat)
            predictions.append(
                mesh_heights(mesh, xy - origin[[0, 2]]) + origin[1] - b.wall_ground
            )
        if len(predictions) != 2:
            continue
        valid = np.isfinite(ref + predictions[0] + predictions[1]) & (ref > 2)
        if not valid.any():
            continue
        cases.append(
            {
                "id": fid,
                "sites": int(valid.sum()),
                "median_absolute_relief_error_m": [
                    float(np.median(abs(v[valid] - ref[valid]))) for v in predictions
                ],
            }
        )
        if tags.get("name") == "Theta Xi Fraternity":
            center = clipped.centroid
            lines = [
                f.centerline
                for f in scenery.features
                if f.kind == "road" and f.centerline is not None
            ]
            obstacles = shapely.union_all(
                [p for k, p, _ in features if k != fid and p.distance(center) < 65]
            )
            choices = []
            for line in lines:
                if line.distance(center) > 42:
                    continue
                for station in np.arange(0, line.length, 2):
                    pt = line.interpolate(station)
                    if not 22 < pt.distance(center) < 42 or pt.distance(obstacles) < 1:
                        continue
                    sight = shapely.LineString([pt, center])
                    if not sight.intersects(obstacles):
                        choices.append((abs(pt.distance(center) - 30), pt))
            pos = np.array(min(choices, key=lambda x: x[0])[1].coords[0])
            camera = {
                "name": tags["name"],
                "eye": (
                    np.array([pos[0], float(surveys[0].ground(*pos)) + 1.65, pos[1]])
                    - origin
                ).tolist(),
                "target": (
                    np.array([center.x, b.wall_ground + 5, center.y]) - origin
                ).tolist(),
            }
            (new / "cameras.json").write_text(json.dumps([camera]))
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
