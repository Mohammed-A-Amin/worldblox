"""Measure the Cambridge office approach up to, but excluding, the door plane."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from mesh_checks import occupied, world_meshes
from trial import load_passages
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid

parser = argparse.ArgumentParser()
parser.add_argument("--round-turns", action="store_true")
args = parser.parse_args()
base = Path("build/cambridge-passage-trial")
candidate = Path("build/cambridge-passage-turns" if args.round_turns else "build/cambridge-passage-entrances")
manifest = json.loads((candidate / "manifest.json").read_text())
origin = np.array(manifest["assembled_origin_east_up_south_m"])
_, scenery, _ = load_passages(Grid(manifest["bounds_wsen"]), Path(".cache/osm"))
way = next(f for f in scenery.features if f.id == "w681114801" and f.kind == "road")
stations = np.arange(.025, way.centerline.length, .05)
xy = np.array([way.centerline.interpolate(s).coords[0] for s in stations]) - origin[[0,2]]
axis = np.gradient(xy,axis=0)
axis /= np.linalg.norm(axis,axis=1)[:,None]
normal = np.column_stack((-axis[:,1],axis[:,0]))
tracks = np.concatenate([xy + normal * d for d in (-.35,0,.35)])
old, new = map(world_meshes, (base,candidate))
changed = [n for n in old if n.endswith("_building") and not np.array_equal(old[n].triangles, new[n].triangles)]
ground = trimesh.util.concatenate([m for n,m in old.items() if n.endswith("_ground")])
floor = mesh_heights(ground, tracks)
xyz = np.column_stack((tracks[:,0],floor,tracks[:,1]))
result = dict(way=way.id,length_m=way.centerline.length,probes_per_height=len(xyz),changed_shells=changed)
for h in (.6,1.6,2.2):
    result[str(h)] = [int(occupied(scene,xyz+[0,h,0]).sum()) for scene in (old,new)]
roofs = [mesh_heights(trimesh.util.concatenate([scene[n] for n in changed]),tracks) for scene in (old,new)]
both = np.isfinite(roofs).all(axis=0)
result["paired_roof_hits"] = int(both.sum())
result["lost_roofs"] = int((np.isfinite(roofs[0]) & ~np.isfinite(roofs[1])).sum())
result["max_roof_change_m"] = float(np.abs(roofs[0][both]-roofs[1][both]).max())
write_json(Path(__file__).with_name("cambridge-office-turns.json" if args.round_turns else "cambridge-office.json"),result)
center = xyz[len(stations):2*len(stations)]
write_json(candidate/"cameras.json",[dict(eye=(center[7]+[0,1.6,0]).tolist(),target=(center[-2]+[0,1.6,0]).tolist())])
print(result)
