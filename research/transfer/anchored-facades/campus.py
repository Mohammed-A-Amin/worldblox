"""Reopen and grade inferred South Hall panes after withholding half its reference apertures."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh

from trial import Opening, evaluate, geometric_matches, mask, reflected
from worldblox.buildings import prepare_building
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.south_hall_elevations import build_elevations
from worldblox.survey import prepare_survey

src=Path("build/berkeley-storey-learned")
root=Path("build/berkeley-anchored-facades")
manifest=json.loads((src/"manifest.json").read_text())
origin=np.array(manifest["assembled_origin_east_up_south_m"])
grid=Grid(manifest["bounds_wsen"])
survey=prepare_survey(grid,Path(".cache/worldblox"),source="global")
fid,poly,tags=next(x for x in load_map(grid,Path(".cache/osm"))[0] if x[2].get("name")=="South Hall")
ground=prepare_building(poly,tags,survey).wall_ground
_,reg=build_elevations(grid,poly,ground)
windows=[]
for i,r in enumerate(reg["openings"]):
    if r["kind"]=="door":continue
    xy=np.array(r["outline_xyz_m"])[:,[0,2]]
    _,_,vh=np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)
    lo,hi=r["sill_navd88_m"],r["head_navd88_m"]
    center=np.array([*r["center_east_south_m"],(lo+hi)/2])
    windows.append(Opening(str(i),r["face"],center,vh[-1],r["width_m"],hi-lo))
seen=[w for w in windows if mask(w,.5)]
hidden=[w for w in windows if not mask(w,.5)]
pred=reflected(seen,3)
scene=trimesh.load(src/"campus.glb",process=False)
def add(w,node,color):
    # Place the diagnostic pane around its reference plane; actual pane depth is unknown.
    x,z,y=w.center
    nx,nz=w.normal
    p=trimesh.creation.box(extents=[w.width,w.height,.18])
    transform=np.eye(4);transform[:3,0]=[nz,0,-nx];transform[:3,2]=[nx,0,nz]
    transform[:3,3]=np.array([x,y,z])-origin
    p.apply_transform(transform);p.visual.face_colors=color
    scene.add_geometry(p,node_name=node)
for i,w in enumerate(seen):add(w,f"observed-{i}",(73,103,119,255))
for folder in ("anchor","inferred"):(root/folder).mkdir(parents=True,exist_ok=True)
scene.export(root/"anchor/campus.glb")
for i,w in enumerate(pred):add(w,f"inferred-{i}",(197,143,69,255))
scene.export(root/"inferred/campus.glb")
reloaded=trimesh.load(root/"inferred/campus.glb",process=False)
centers=[]
for i,w in enumerate(pred):
    mat,k=reloaded.graph[f"inferred-{i}"]
    p=reloaded.geometry[k].copy();p.apply_transform(mat)
    x,y,z=p.bounds.mean(axis=0)+origin
    centers.append(np.array([x,z,y]))
result=dict(visible=len(seen),hidden=len(hidden),proposed=len(pred),reloaded_matches=len(geometric_matches(centers,hidden)),
            distances_m=geometric_matches(centers,hidden),coverage_trials=evaluate([windows]))
(root/"inferred/cameras.json").write_bytes(Path("build/berkeley-window-row-preview/cameras.json").read_bytes())
Path(__file__).with_name("south-hall.json").write_text(json.dumps(result,indent=2)+"\n")
print({k:v for k,v in result.items() if k!="coverage_trials"})
