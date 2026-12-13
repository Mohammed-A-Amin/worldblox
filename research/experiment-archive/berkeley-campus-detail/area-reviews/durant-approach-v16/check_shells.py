"""Check walkway clearance against packed V16 collision geometry."""
import json
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name,geometry_columns,once
from native_davis_west import payload,read_mesh_blob,read_payload
from prepare import DETAIL,HERE,ORIGIN,load_native,mesh_heights,nearby,source_data
from native_durant_landing import LENGTH,pose,survey_level

ctx=source_data()
a,basis=pose(ctx)
d,l=np.meshgrid(np.linspace(.028,LENGTH,41),np.linspace(-.7,.7,9))
coords=np.c_[d.ravel(),l.ravel()]
world=coords@basis+a
*_,staged=load_native(HERE/"durant-supported-candidate.rbxlx")
route,_=nearby(ctx,staged)
grade=mesh_heights(route,world)
assert np.isfinite(grade).all()
low,high=world.min(axis=0),world.max(axis=0)

place=once(DETAIL/"ground-photo-campus-v16-verified")
tree=ET.parse(place)
parts=payload(tree.getroot())
_,meta,*_=read_payload(parts)
refs=children_by_name(parts["Geometry"])
tested=0
blocked=[]
for e in meta["meshes"]:
    if not e.get("collisionProxy"):
        continue
    center=np.asarray(e["center"])*.28+ORIGIN
    if not ((low-70<=center[[0,2]])&(center[[0,2]]<=high+70)).all():
        continue
    blob=read_mesh_blob(refs[e["key"]],e["key"])
    points=(geometry_columns(e,blob)[0].astype(float)+e["center"])*.28+ORIGIN
    xyz=points.reshape(-1,3)
    if not ((xyz.min(axis=0)[[0,2]]<=high)&(xyz.max(axis=0)[[0,2]]>=low)).all():
        continue
    faces=np.arange(len(xyz)).reshape(-1,3)
    body=trimesh.Trimesh(xyz,faces,process=False)
    top=mesh_heights(body,world)
    bottom=mesh_heights(trimesh.Trimesh(xyz,faces[:,::-1],process=False),world)
    contacts=(top>grade+.03)&(bottom<grade+1.85)
    tested+=1
    if contacts.any():
        blocked.append({"node":e["node"],"hits":int(contacts.sum())})
assert not blocked
out={"tested_route_centers":len(world),"local_overlapping_horizontal_proxies_considered":tested,
     "ground_level_collision_intersections":blocked}
(HERE/"clearance-audit.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
