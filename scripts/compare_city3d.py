"""Score the official City3D OBJ against frozen Berkeley roof targets. The geometry
comes from CLI_Example_1. Only reference positions covered by both methods are paired.
"""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
import trimesh

from scripts.compare_arnis import double_sided_heights, summarize
from worldblox.buildings import roof_heights, shell
from worldblox.experiment import prepare_cases
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.policy import read_program
from worldblox.survey import prepare_survey

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--obj", type=Path, required=True)
p.add_argument("--feature", action="append", default=[])
p.add_argument("--out", type=Path, required=True)
p.add_argument("--cache", type=Path, default=Path(".cache"))
p.add_argument("--experiment", type=Path, default=Path("build/experiment"))
args = p.parse_args()
path = args.obj
faces = []
vertices = []
for ln in path.read_text().splitlines():
    t = ln.split()
    if not t:
        continue
    if t[0] == "v":
        vertices.append([float(i) for i in t[1:4]])
    if t[0] == "f":
        faces.append([int(n.split("/")[0]) - 1 for n in t[1:]])
v = np.array(vertices)
triangles = []
for f in faces:
    coords = v[f]
    normal = np.cross(coords, np.roll(coords, -1, axis=0)).sum(axis=0)
    plane = np.delete(coords, np.argmax(np.abs(normal)), axis=1)
    idx = earcut.triangulate_float64(plane, np.array([len(f)], dtype="u4"))
    triangles.extend(np.asarray(f)[idx].reshape(-1, 3))
mesh = trimesh.Trimesh(
    v[:, [0, 2, 1]] * [1, 1, -1], np.asarray(triangles), process=False
)
# Both methods keep their source-elevation datum; no fit to held-out samples.
split = json.loads((args.experiment / "split.json").read_text())
grid = Grid()
features, _, source = load_map(grid, args.cache / "osm")
survey = prepare_survey(grid, args.cache / "worldblox")
_, cases = prepare_cases(features, survey)
if split["locked"] != [c.feature_id for c in cases] or split["source_snapshot"] != {
    "map": source["responses_sha256"],
    "survey": survey.provenance["primary_lidar"]["snapshot_manifest_sha256"],
}:
    raise ValueError("Frozen sources or split changed")
if args.feature:
    if not set(args.feature) <= set(split["locked"]):
        raise ValueError("Unknown frozen ID")
    cases = [c for c in cases if c.feature_id in args.feature]
policy = read_program(json.loads((args.experiment / "frozen_policy.json").read_text()))
rows = []
per = {}
for c in cases:
    a = double_sided_heights(mesh, c.targets_xy)
    ts, _, _ = roof_heights(c.building, policy, c.train_mask)
    m = shell(c.building, ts)
    m = trimesh.load(
        BytesIO(m.export(file_type="glb")), force="mesh", file_type="glb", process=False
    )
    b = double_sided_heights(m, c.targets_xy)
    r = (c.feature_id, c.targets_z, a, b)
    rows.append(r)
    per[c.feature_id] = summarize([r])


def labels(d):
    return {k.replace("arnis", "city3d"): v for k, v in d.items()}


r = {
    "upstream": "https://github.com/tudelft3d/City3D/tree/4e91afb85b7678ea34d6c1346e42f91264b42ba0",
    "reference": "2018 registered airborne proxy, frozen eastern building subset",
    "native_obj_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "native_obj_polygons": len(faces),
    "native_obj_vertices": len(v),
    "metric": "vertical double-sided first hit at identical test XY positions, native absolute height, concave OBJ polygons triangulated with earcut",
    "frozen_policy": policy.name,
    "bounds": mesh.bounds.tolist(),
    "all": labels(summarize(rows)),
    "per_building": {k: labels(w) for k, w in per.items()},
}
args.out.write_text(json.dumps(r, indent=2) + "\n")
print(json.dumps(r["all"], indent=2), r["bounds"])
