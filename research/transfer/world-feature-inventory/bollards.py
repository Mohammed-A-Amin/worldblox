"""Check the exported barrier geometry at every in-bounds mapped bollard node."""

import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

old = Path("build/global-door-thresholds/berkeley")
new = Path("build/global-feature-inventory/berkeley")
grid = Grid()
_, s, _ = load_map(grid, Path(".cache/osm"))
origin = np.array(
    json.loads((new / "manifest.json").read_bytes())["assembled_origin_east_up_south_m"]
)
survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
features = [
    f for f in s.features if f.kind == "bollard" and grid.polygon.covers(f.geometry)
]
xz = np.array([f.geometry.coords[0] for f in features])
levels = survey.ground(*xz.T)
rows = [
    {
        "id": f.id,
        "material_tag": f.tags.get("material"),
        "height_tag": f.tags.get("height"),
    }
    for f in features
]
for label, p in [("before", old), ("after", new)]:
    scene = trimesh.load(p / "campus.glb", force="scene", process=False)
    for idx, f in enumerate(features):
        mat = f.tags.get("material", "metal")
        mat = mat if mat in {"stone", "wood", "concrete"} else "metal"
        hits = []
        for n in scene.graph.nodes_geometry:
            if n.rsplit("_", 2)[-2] != mat:
                continue
            matrix, key = scene.graph[n]
            mesh = scene.geometry[key].copy()
            bounds = mesh.bounds[:, [0, 2]] + matrix[[0, 2], 3] + origin[[0, 2]]
            if np.any(xz[idx] < bounds[0]) or np.any(xz[idx] > bounds[1]):
                continue
            mesh.apply_transform(matrix)
            h = (
                mesh_heights(mesh, xz[idx : idx + 1] - origin[[0, 2]])[0]
                + origin[1]
                - levels[idx]
            )
            if np.isfinite(h):
                hits.append(float(h))
        rows[idx][label] = max(hits) if hits else None
idx = next(
    i
    for i, f in enumerate(features)
    if f.tags.get("material") == "steel" and f.tags.get("bollard") == "fixed"
)
target = xz[idx]
ways = [
    f.centerline
    for f in s.features
    if f.kind == "road" and f.geometry.covers(features[idx].geometry)
]
line = min(ways, key=lambda l: l.distance(features[idx].geometry))
pos = np.array(
    line.interpolate(max(0, line.project(features[idx].geometry) - 3)).coords[0]
)
if np.linalg.norm(pos - target) < 2:
    pos = np.array(
        line.interpolate(
            min(line.length, line.project(features[idx].geometry) + 3)
        ).coords[0]
    )
cam = {
    "name": features[idx].id,
    "eye": ([pos[0], float(survey.ground(*pos)) + 1.85, pos[1]] - origin).tolist(),
    "target": ([target[0], levels[idx] + 0.55, target[1]] - origin).tolist(),
}
(new / "cameras.json").write_text(json.dumps([cam]))
Path(__file__).with_name("bollard-probes.json").write_text(
    json.dumps(rows, indent=2) + "\n"
)
print(len(rows), sum(r["after"] is not None and 0.7 < r["after"] < 1.3 for r in rows))
