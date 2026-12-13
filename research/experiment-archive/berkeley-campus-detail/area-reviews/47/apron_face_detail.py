from pathlib import Path
import numpy as np
from build_portal import payload_geometry, BUILD, EDGE_ID, OBS, HERE
from audit_native_walls import read_manifest
from benchmark_native import once, read
from worldblox.architectural_facade import WallFrame
p=once(BUILD)
m=read_manifest(BUILD)
o=np.asarray(m["assembled_origin_east_up_south_m"])
e=read(OBS)["features"][EDGE_ID]
start=np.asarray(e["start"])-o[[0,2]]
f=WallFrame.from_edge(start,start+np.asarray(e["axis"])*e["length_m"])
name="r02_c05_concrete_3"
mesh=payload_geometry(p,lambda n:n==name)[name]
local=f.project(mesh.triangles.reshape(-1,3)).reshape(-1,3,3); local[:,:,1]+=o[1]
scope=np.flatnonzero((local[:,:,0].min(axis=1)<.90)&(local[:,:,0].max(axis=1)>.6)&
    (local[:,:,2].min(axis=1)<2.4)&(local[:,:,2].max(axis=1)>.04)&
    (local[:,:,1].min(axis=1)>98.57)&(local[:,:,1].max(axis=1)<99.19))
for index in scope:
 print(index,local[index].round(4).tolist(), np.cross(local[index,1]-local[index,0],local[index,2]-local[index,0]).round(4))
