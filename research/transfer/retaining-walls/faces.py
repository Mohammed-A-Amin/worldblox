"""Shoot horizontal rays into the exported soil bank on the mapped lower side."""

import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights

out = Path("build/retaining-wall-profile/breakline")
here = Path(__file__).parent
rows = json.loads((here / "grade.json").read_bytes())["stations"]
origin = np.array(
    json.loads((out / "manifest.json").read_bytes())["assembled_origin_east_up_south_m"]
)
scene = trimesh.load(out / "campus.glb", force="scene", process=False)
ground, soil = [], []
for n in scene.graph.nodes_geometry:
    if n.endswith("_ground") or "_retained_soil_" in n:
        transform, key = scene.graph[n]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(transform)
        (ground if n.endswith("_ground") else soil).append(mesh)
target = np.array([r["center"] for r in rows]) - origin[[0, 2]]
left = np.array([r["left"] for r in rows])
base = mesh_heights(trimesh.util.concatenate(ground), target)
eye = np.column_stack(
    [target[:, 0] - 0.3 * left[:, 0], base + 0.2, target[:, 1] - 0.3 * left[:, 1]]
)
dirs = np.column_stack([left[:, 0], np.zeros(len(left)), left[:, 1]])
bank = trimesh.util.concatenate(soil)
hits, idx, tri = bank.ray.intersects_location(eye, dirs, multiple_hits=False)
gap = np.linalg.norm(hits[:, [0, 2]] - target[idx], axis=1)
ok = (gap < 0.05) & (abs(bank.face_normals[tri, 1]) < 0.02)
groups = {}
for r in rows:
    groups.setdefault(r["way"], [0, 0])[1] += 1
for j in idx[ok]:
    groups[rows[j]["way"]][0] += 1
report = {
    "tested_stations": len(target),
    "wall_face_hits": int(ok.sum()),
    "tested_ways": len(groups),
    "ways_with_face_hits": sum(a > 0 for a, _ in groups.values()),
    "hits_and_probes_by_way": groups,
}
(here / "faces.json").write_text(json.dumps(report, indent=2) + "\n")
print({k: v for k, v in report.items() if k != "hits_and_probes_by_way"})
