"""Visualize and score an isolated hypothetical window layer on the exported South Hall shell."""
from pathlib import Path
import json
import numpy as np
import trimesh
from types import SimpleNamespace

from grade import layout, score
from worldblox.buildings import prepare_building
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.south_hall_elevations import build_elevations
from worldblox.survey import prepare_survey

src=Path("build/berkeley-storey-learned")
out=Path("build/berkeley-window-row-preview")
out.mkdir(exist_ok=True)
manifest=json.loads((src/"manifest.json").read_text())
origin=np.asarray(manifest["assembled_origin_east_up_south_m"])
grid=Grid(manifest["bounds_wsen"])
features=load_map(grid,Path(".cache/osm"))[0]
fid,p,t=next(f for f in features if f[2].get("name")=="South Hall")
survey=prepare_survey(grid,Path(".cache/worldblox"),source="global")
ground=prepare_building(p,t,survey).wall_ground
scene=trimesh.load(src/"campus.glb",process=False)
node=next(n for n in scene.graph.nodes_geometry if fid in n and n.endswith("_building"))
mat,key=scene.graph[node]
shell=scene.geometry[key].copy();shell.apply_transform(mat)
ctr=np.asarray(p.representative_point().coords[0])
height=mesh_heights(shell,np.array([ctr-origin[[0,2]]]))[0]+origin[1]-ground
count=int(t["building:levels"])
pred=layout(p,0,height,count)
for i,(x,z,y,nx,nz) in enumerate(pred):
    pane=trimesh.creation.box(extents=(1.15,1.4,.08))
    transform=np.eye(4)
    transform[:3,0]=[nz,0,-nx];transform[:3,2]=[nx,0,nz]
    transform[:3,3]=np.array([x,ground+y,z])-origin
    pane.apply_transform(transform)
    pane.visual.face_colors=(74,98,105,255)
    scene.add_geometry(pane,node_name=f"hypothesis-{i}")
scene.export(out/"campus.glb")
loaded=trimesh.load(out/"campus.glb",process=False)
centers=[]
for i,row in enumerate(pred):
    transform,key=loaded.graph[f"hypothesis-{i}"]
    mesh=loaded.geometry[key].copy();mesh.apply_transform(transform)
    x,y,z=mesh.bounds.mean(axis=0)+origin
    centers.append([x,z,y-ground,*row[3:]])
_,reg=build_elevations(grid,p,0)
truth=[]
kinds={}
for w in reg["openings"]:
    kinds[w["kind"]]=kinds.get(w["kind"],0)+1
    if "door" in w["kind"]:continue
    outline=np.asarray(w["outline_xyz_m"])
    xy=outline[:,[0,2]]
    _,_,vh=np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)
    pos=[*w["center_east_south_m"],(w["sill_navd88_m"]+w["head_navd88_m"])/2]
    truth.append(SimpleNamespace(center=pos,normal=vh[-1]))
levels=(np.arange(count)+.55)*height/count
record=dict(height_m=height,levels=count,annotation_kinds=kinds,**score(np.asarray(centers),truth,levels))
Path(__file__).with_name("south-hall.json").write_text(json.dumps(record,indent=2)+"\n")
eye=ctr+[34,16]
cam=dict(name=fid,eye=([eye[0],float(survey.ground(*eye))+1.65,eye[1]]-origin).tolist(),
         target=([ctr[0],ground+height*.38,ctr[1]]-origin).tolist())
(out/"cameras.json").write_text(json.dumps([cam]))
print(record)
