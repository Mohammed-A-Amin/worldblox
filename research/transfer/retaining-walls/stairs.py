"""Check whether adjusting terrain buries or exposes unchanged exported treads."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import _stair_count, load_map
from worldblox.survey import prepare_survey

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
base = Path("build/global-feature-inventory/berkeley")
other = Path("build/retaining-wall-profile") / variant
origin = np.array(
    json.loads((base / "manifest.json").read_bytes())[
        "assembled_origin_east_up_south_m"
    ]
)
g = Grid()
_, s, _ = load_map(g, Path(".cache/osm"))
survey = prepare_survey(g, Path(".cache/worldblox"), source="global")
cases = []
for f in s.features:
    if f.kind != "steps":
        continue
    n = _stair_count(f)
    for station in (np.arange(n) + 0.5) / n:
        p = f.centerline.interpolate(station, normalized=True)
        if g.polygon.contains(p):
            cases.append((p.x, p.y, f.material))
xy = np.array([r[:2] for r in cases])
mats = np.array([r[2] for r in cases])
expected = survey.ground(*xy.T) + 0.20 - origin[1]


def hit(scene, predicate, coords):
    chunks = []
    for node in scene.graph.nodes_geometry:
        if predicate(node):
            matrix, key = scene.graph[node]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(matrix)
            chunks.append(mesh)
    return mesh_heights(trimesh.util.concatenate(chunks), coords - origin[[0, 2]])


clear = []
for folder in (base, other):
    sc = trimesh.load(folder / "campus.glb", force="scene", process=False)
    y = hit(sc, lambda name: name.endswith("_ground") or "_retained_soil_" in name, xy)
    paved = np.empty(len(y))
    for mat in set(mats):
        mask = mats == mat
        paved[mask] = hit(
            sc, lambda name, m=mat: name.rsplit("_", 2)[-2] == m, xy[mask]
        )
    clear.append(np.where(abs(expected - paved) < 0.005, paved - y, np.nan))
a, b = clear
valid = np.isfinite(a + b)
changed = valid & (abs(b - a) > 0.02)
report = {
    "supported_centers": int(valid.sum()),
    "changed_over_2cm": int(changed.sum()),
    "formerly_exposed_now_buried": int((changed & (a >= 0) & (b < 0)).sum()),
    "formerly_buried_now_exposed": int((changed & (a < 0) & (b >= 0)).sum()),
    "changed_center_clearance_range_m": [
        float(np.nanmin(b[changed])),
        float(np.nanmax(b[changed])),
    ]
    if changed.any()
    else None,
}
Path(__file__).with_name(
    f"stairs-{variant}.json" if variant != "berkeley" else "stairs.json"
).write_text(json.dumps(report, indent=2) + "\n")
print(report)
