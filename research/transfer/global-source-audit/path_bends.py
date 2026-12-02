"""Probe geometric gaps in both actual exports at identical path coordinates."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import shapely
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

root = Path("build/global-path-bends/final")
base = Path("build/global-bbox-source-audit/berkeley-painted")
grid = Grid()
cache = Path(".cache/osm")
with patch("worldblox.mapdata._join_split_paths", return_value={}):
    _, old, _ = load_map(grid, cache)
buildings, new, _ = load_map(grid, cache)
origin = np.array(
    json.loads((root / "manifest.json").read_bytes())[
        "assembled_origin_east_up_south_m"
    ]
)
samples = []
for f, g in zip(old.features, new.features, strict=True):
    assert f.id == g.id
    if f.kind != "road" or f.geometry.equals(g.geometry):
        continue
    diff = g.geometry.difference(f.geometry).intersection(grid.polygon)
    if diff.is_empty:
        continue
    neighbors = [
        old.features[i].geometry
        for i in old.index.query(diff)
        if old.features[i].kind == "road"
    ]
    diff = diff.difference(shapely.union_all(neighbors))
    for poly in getattr(diff, "geoms", [diff]):
        if poly.area < 0.005:
            continue
        # Keep the ray away from boolean slivers and float32 pavement boundaries.
        center_radius = shapely.maximum_inscribed_circle(poly, tolerance=0.002)
        if center_radius.length < 0.01:
            continue
        point = shapely.Point(center_radius.coords[0])
        samples.append(
            {
                "way": f.id,
                "material": f.material,
                "area_m2": poly.area,
                "xz": list(point.coords[0]),
            }
        )
for label, folder in [("before", base), ("after", root)]:
    scene = trimesh.load(folder / "campus.glb", force="scene", process=False)
    for mat in {s["material"] for s in samples}:
        parts = []
        for node in scene.graph.nodes_geometry:
            if node.rsplit("_", 2)[-2] != mat:
                continue
            transform, key = scene.graph[node]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(transform)
            parts.append(mesh)
        subset = [s for s in samples if s["material"] == mat]
        heights = mesh_heights(
            trimesh.util.concatenate(parts),
            np.array([s["xz"] for s in subset]) - origin[[0, 2]],
        )
        for s, h in zip(subset, heights, strict=True):
            s[label] = float(h + origin[1]) if np.isfinite(h) else None
changed = [s for s in samples if s["before"] is None and s["after"] is not None]
obstacles = shapely.STRtree(
    [poly for _, poly, _ in buildings]
    + [
        f.geometry
        for f in new.features
        if f.kind in {"bridge", "wall", "steps", "waterway"}
    ]
)
ways = {f.id: f for f in new.features}
for selected in sorted(changed, key=lambda s: -s["area_m2"]):
    p = np.array(selected["xz"])
    feature = ways[selected["way"]]
    coords = np.array(feature.centerline.coords)
    if np.linalg.norm(p - coords[0]) > np.linalg.norm(p - coords[-1]):
        coords = coords[::-1]
    v = coords[1] - coords[0]
    eye = p + 3.5 * v / np.linalg.norm(v)
    corridor = shapely.LineString([eye, p]).buffer(1)
    if not len(obstacles.query(corridor, predicate="intersects")):
        break
else:
    raise ValueError("No unobstructed path bend camera")
survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
camera = {
    "name": feature.id,
    "eye": ([eye[0], float(survey.ground(*eye)) + 1.85, eye[1]] - origin).tolist(),
    "target": ([p[0], selected["after"], p[1]] - origin).tolist(),
}
(root / "cameras.json").write_text(json.dumps([camera]))
report = {
    "probes": len(samples),
    "newly_covered": len(changed),
    "missing_after": sum(s["after"] is None for s in samples),
    "rendered_way": feature.id,
    "samples": samples,
}
Path(__file__).with_name("path-bends-grade.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print({k: v for k, v in report.items() if k != "samples"})
