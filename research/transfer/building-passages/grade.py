"""Test body-height clearance against the complete exported building shells."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from trial import load_passages, passages
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid

parser = argparse.ArgumentParser()
parser.add_argument("--before", type=Path, default=Path("build/berkeley-door-normals"))
parser.add_argument("--after", type=Path, default=Path("build/berkeley-passages"))
parser.add_argument("--report", type=Path, default=Path(__file__).with_name("results.json"))
parser.add_argument("--covered-stairs", action="store_true")
args = parser.parse_args()
before, after = args.before, args.after
manifest = json.loads((after/"manifest.json").read_bytes())
grid = Grid(manifest["bounds_wsen"])
load_passages(grid,Path(".cache/osm"),include_steps=args.covered_stairs)
origin = np.array(manifest["assembled_origin_east_up_south_m"])
from mesh_checks import world_meshes, occupied

old,new = map(world_meshes,(before,after))
terrain = trimesh.util.concatenate([m for n,m in old.items() if n.endswith("_ground")])
rows, cameras = [], []
for f in passages:
    stations = np.arange(.25,f.centerline.length,.5)
    xy = np.array([f.centerline.interpolate(s).coords[0] for s in stations]) - origin[[0,2]]
    floor = mesh_heights(terrain,xy)
    covered = np.isfinite(floor)
    xy, floor = xy[covered], floor[covered]
    if not len(xy):
        continue
    xyz = np.column_stack((xy[:,0],floor,xy[:,1]))
    row = dict(way=f.id,stations=len(xy),outside_terrain=int((~covered).sum()),height_checks={})
    for h in (.6,1.6,2.2):
        body = xyz+[0,h,0]
        a,b = occupied(old,body),occupied(new,body)
        row["height_checks"][str(h)] = dict(before_inside=int(a.sum()),after_inside=int(b.sum()),newly_blocked=int((~a & b).sum()))
        if h==1.6 and np.any(a & ~b):
            idx = np.flatnonzero(a & ~b)[0]
            look = min(idx+3,len(body)-1)
            direction = body[look]-body[idx]
            direction[1]=0
            if np.linalg.norm(direction)>0:
                eye = body[idx]-direction/np.linalg.norm(direction)*3
                cameras.append(dict(name=f.id,eye=eye.tolist(),target=body[look].tolist()))
    paving = [m for name,m in new.items() if name.rsplit("_",2)[-2] == f.material]
    paved = mesh_heights(trimesh.util.concatenate(paving),xy)
    exposed = np.isfinite(paved) & (paved >= floor-.015) & (paved <= floor+.45)
    row["exposed_approach_material"] = int(exposed.sum())
    owners = [ftr["id"] for ftr in manifest["features"] for piece in ftr["pieces"]
              if any(rec["way"] == f.id for rec in piece.get("pedestrian_passages", []))]
    names = [n for n in old if n.endswith("_building") and any("_"+owner+"_" in n for owner in owners)]
    if names:
        roofs = [mesh_heights(trimesh.util.concatenate([meshes[n] for n in names]),xy) for meshes in (old,new)]
        both = np.isfinite(roofs).all(axis=0)
        row["roof_hits_lost"] = int((np.isfinite(roofs[0]) & ~np.isfinite(roofs[1])).sum())
        row["max_graded_roof_change_m"] = round(float(np.abs(roofs[0][both]-roofs[1][both]).max()),5) if both.any() else None
    rows.append(row)
write_json(after/"cameras.json",cameras)
changed = []
buildings = {n for n in old if n.endswith("_building")}
assert buildings == {n for n in new if n.endswith("_building")}
for name in sorted(buildings):
    # Containment tests merge corner vertices in place. Compare the world triangles directly.
    a, b = old[name].triangles, new[name].triangles
    if not np.array_equal(a, b):
        changed.append(name)
write_json(args.report,dict(bounds=grid.bounds, building_meshes=len(buildings), changed_shells=changed, routes=rows,carved=[(f["id"],p["pedestrian_passages"]) for f in manifest["features"] for p in f["pieces"] if "pedestrian_passages" in p]))
print(rows)
