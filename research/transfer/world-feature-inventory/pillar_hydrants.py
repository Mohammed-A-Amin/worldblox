"""Read back metal at mapped pillar hydrants in the compiled Berkeley GLB."""
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

folder = Path("build/berkeley-pillar-hydrants")
manifest = json.loads((folder / "manifest.json").read_text())
grid = Grid(manifest["bounds_wsen"])
origin = np.array(manifest["assembled_origin_east_up_south_m"])
survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
_, scenery, _ = load_map(grid, Path(".cache/osm"))
features = [f for f in scenery.features if f.kind == "pillar_hydrant" and grid.polygon.covers(f.geometry)]
xz = np.array([f.geometry.coords[0] for f in features])
ground = survey.ground(*xz.T)
heights = np.full(len(xz), np.nan)
scene = trimesh.load(folder / "campus.glb", process=False)
for node in scene.graph.nodes_geometry:
    if node.rsplit("_", 2)[-2] != "metal":
        continue
    transform, key = scene.graph[node]
    mesh = scene.geometry[key].copy()
    mesh.apply_transform(transform)
    mesh.apply_translation(origin)
    lo, hi = mesh.bounds[:, [0, 2]]
    inside = ((xz >= lo) & (xz <= hi)).all(axis=1)
    if inside.any():
        hits = mesh_heights(mesh, xz[inside]) - ground[inside]
        heights[inside] = np.fmax(heights[inside], hits)
rows = [dict(id=f.id, height_tag=f.tags.get("height"), metal_above_ground_m=float(h) if np.isfinite(h) else None)
        for f, h in zip(features, heights)]
Path(__file__).with_name("pillar-hydrants-grade.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
print(len(rows), np.isfinite(heights).sum(), np.nanmin(heights), np.nanmax(heights))
