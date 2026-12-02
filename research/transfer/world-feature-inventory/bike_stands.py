"""Read back stand crowns, gaps along the mapped row, and clearance below crowns."""
from pathlib import Path
import json
import argparse
import numpy as np
import trimesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.experiment import mesh_heights

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("city",choices=["berkeley","cambridge"])
city=parser.parse_args().city
base=Path("build")/(city+"-fence-rails")
after=Path("build")/(city+"-bike-stands")
manifest=json.loads((base/"manifest.json").read_text())
origin=np.array(manifest["assembled_origin_east_up_south_m"])
grid=Grid(manifest["bounds_wsen"])
survey=prepare_survey(grid,Path(".cache/worldblox"),source="global")
_,scenery,_=load_map(grid,Path(".cache/osm"))
features=[f for f in scenery.features if f.kind=="bike_stands" and grid.polygon.intersects(f.centerline)]
sites=[];labels=[]
for f in features:
    line=f.centerline
    count=(int(f.tags["capacity"])+1)//2
    for j in range(1,2*count):
        p=line.interpolate(j/(2*count),normalized=True)
        if grid.polygon.covers(p):
            sites.append(p.coords[0])
            labels.append((f.id,"crown" if j%2 else "gap"))
xy=np.array(sites); ground=survey.ground(*xy.T)
results={}
for name,folder in (("before",base),("after",after)):
    scene=trimesh.load(folder/"campus.glb",process=False)
    top=np.full(len(xy),np.nan)
    occupied=np.zeros(len(xy),bool)
    for n in scene.graph.nodes_geometry:
        if "_metal_" not in n:continue
        matrix,key=scene.graph[n]
        mesh=scene.geometry[key].copy();mesh.apply_transform(matrix);mesh.apply_translation(origin)
        lo,hi=mesh.bounds[:,[0,2]]
        ids=((xy>=lo)&(xy<=hi)).all(axis=1)
        if not ids.any():continue
        top[ids]=np.fmax(top[ids],mesh_heights(mesh,xy[ids])-ground[ids])
        mesh.merge_vertices(merge_norm=True,merge_tex=True)
        occupied[ids]|=mesh.contains(np.column_stack((xy[ids,0],ground[ids]+.4,xy[ids,1])))
    for f in features:
        counts={}
        for kind in ("crown","gap"):
            ids=np.array([r==(f.id,kind) for r in labels])
            counts[kind]=dict(sites=int(ids.sum()),near_expected_height=int((abs(top[ids]-.8)<.12).sum()),occupied_at_40cm=int(occupied[ids].sum()))
        results.setdefault(f.id,dict(capacity=int(f.tags["capacity"])))[name]=counts
Path(__file__).with_name(city+"-bike-stands.json").write_text(json.dumps(results,indent=2)+"\n")
f=max(features,key=lambda f:f.centerline.length)
line=f.centerline
center=np.array(line.interpolate(.5,normalized=True).coords[0])
direction=np.array(line.interpolate(.52,normalized=True).coords[0])-center
direction/=np.linalg.norm(direction)
eye=center+3.4*direction+4.2*np.array([-direction[1],direction[0]])
cam=dict(name=f.id,eye=([eye[0],float(survey.ground(*eye))+1.65,eye[1]]-origin).tolist(),
         target=([center[0],float(survey.ground(*center))+.55,center[1]]-origin).tolist())
(after/"cameras.json").write_text(json.dumps([cam]))
print(results)
