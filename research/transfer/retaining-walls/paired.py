"""Evaluate paired exported transects, including tails and a fixed pedestrian camera."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Point

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group()
group.add_argument(
    "--preserve-stairs", action="store_const", dest="variant", const="protected"
)
group.add_argument(
    "--breakline", action="store_const", dest="variant", const="breakline"
)
variant = parser.parse_args().variant or "berkeley"
protected = variant == "protected"
out = Path("build/retaining-wall-profile") / variant
here = Path(__file__).parent
rows = json.loads((here / "grade.json").read_bytes())["stations"]
origin = np.array(
    json.loads((out / "manifest.json").read_bytes())["assembled_origin_east_up_south_m"]
)
scene = trimesh.load(out / "campus.glb", force="scene", process=False)
meshes = []
for n in scene.graph.nodes_geometry:
    if n.endswith("_ground") or "_retained_soil_" in n:
        matrix, key = scene.graph[n]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(matrix)
        meshes.append(mesh)
ground = trimesh.util.concatenate(meshes)
center = np.array([r["center"] for r in rows])
left = np.array([r["left"] for r in rows])
xy = np.concatenate((center + 1.5 * left, center - 1.5 * left))
heights = mesh_heights(ground, xy - origin[[0, 2]])
pred = heights[: len(center)] - heights[len(center) :]
summary = {}
for year in ("2018", "2021"):
    groups = {}
    for r, v in zip(rows, pred, strict=True):
        if r[year] is not None and r["mesh"] is not None and np.isfinite(v):
            groups.setdefault(r["way"], []).append(
                abs(np.array([r["mesh"], v]) - r[year])
            )
    errs = np.array([np.median(e, axis=0) for e in groups.values()])
    summary[year] = {
        "ways": len(errs),
        "stations": sum(map(len, groups.values())),
        "median_m": np.median(errs, axis=0).tolist(),
        "p90_m": np.quantile(errs, 0.9, axis=0).tolist(),
        "better_by_over_1cm": int((errs[:, 1] < errs[:, 0] - 0.01).sum()),
        "worse_by_over_1cm": int((errs[:, 1] > errs[:, 0] + 0.01).sum()),
    }
grid = Grid()
_, scenery, _ = load_map(grid, Path(".cache/osm"))
paths = [
    f.centerline
    for f in scenery.features
    if f.kind == "road" and f.tags.get("highway") in ("footway", "path", "pedestrian")
]
for i in np.argsort(-np.abs(pred - np.array([r["mesh"] for r in rows]))):
    target = Point(center[i])
    path = min(paths, key=lambda l: l.distance(target))
    eye = path.interpolate(path.project(target))
    if not 2.5 < eye.distance(target) < 8:
        continue
    xz = np.array([eye.coords[0], center[i]]) - origin[[0, 2]]
    y = mesh_heights(ground, xz)
    camera = {
        "name": rows[i]["way"],
        "eye": [xz[0, 0], y[0] + 1.7, xz[0, 1]],
        "target": [xz[1, 0], y[1] + 0.25, xz[1, 1]],
    }
    if protected:
        camera = json.loads((out.parent / "berkeley/cameras.json").read_bytes())[0]
    (out / "cameras.json").write_text(json.dumps([camera]))
    break
(
    here / (f"paired-{variant}.json" if variant != "berkeley" else "paired.json")
).write_text(json.dumps(summary, indent=2) + "\n")
print(summary)
