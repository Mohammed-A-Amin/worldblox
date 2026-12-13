from pathlib import Path
import numpy as np
import json
import shapely
import trimesh

from build_portal import BUILD, HOST, HERE, OBS, EDGE_ID, payload_geometry
from audit_native_walls import read_manifest
from benchmark_native import once, read
from worldblox.architectural_facade import WallFrame

m=read_manifest(BUILD)
o=np.asarray(m["assembled_origin_east_up_south_m"])
e=read(OBS)["features"][EDGE_ID]
start=np.asarray(e["start"])-o[[0,2]]
frame=WallFrame.from_edge(start,start+np.asarray(e["axis"])*e["length_m"])
aim=frame.position([[1.69,98.42-o[1]]],.18)[0]
place=once(BUILD)
scale=m["meters_per_stud"]
infos=read(place.with_name("conversion.json"))["meshes"]
candidates={
    mesh["node"]
    for mesh in infos
    if mesh["node"].startswith(("r02_c05_", "r02_c06_"))
    and (np.linalg.norm((np.asarray(mesh["center"])*scale-aim)[[0,2]]) < 34
         or any(layer in mesh["node"] for layer in ("_ground","_pavers_","_concrete_","_brick_")))
}
print('nodes within 34m',len(candidates))
for node in sorted(candidates):
 if any(k in node for k in ('bridge','connector','protection','stairs','survey','steps')):
  print('candidate',node)
meshes=payload_geometry(place,lambda node: node in candidates)
stations=np.r_[np.linspace(.65,1.04,25), .7828771273040697, 1.69, 2.50]
dips=np.array([-.55,-.35,-.12,0,.18,.35,.55,.9,1.3,2.,3.])
s,d=np.meshgrid(stations,dips)
sample=np.c_[s.flatten(),np.full(len(s.flatten()),65.),d.flatten()]
eyes=frame.position(sample[:,:2],sample[:,2])
rays=np.broadcast_to(np.array([0,-1,0]),eyes.shape).copy()
results=[[] for xy in eyes]
detail={}
for name,mesh in meshes.items():
    hits,which,face=mesh.ray.intersects_location(eyes,rays,multiple_hits=True)
    for point,index,face_id in zip(hits,which,face,strict=True):
        y=point[1]+o[1]
        if not 97.4<y<100.3:continue
        results[index].append([y,name,int(face_id)])
        detail[name]=mesh
for row in range(len(dips)):
 print('d',round(float(dips[row]),3))
 for idx in range(row*len(stations),(row+1)*len(stations)):
  all_hits=sorted(results[idx],reverse=True)
  stable=[(round(hit[0],3),hit[1].replace('r02_c05_','').replace('r02_c06_',''),hit[2]) for hit in all_hits]
  if stable: print(round(float(sample[idx,0]),3), stable[:4])
data={
    "first_obstructions": {
        name:{
            "bounds_local_m":np.c_[[(frame.project(mesh.vertices)[:,j]).min() for j in range(3)],
                                   [(frame.project(mesh.vertices)[:,j]).max() for j in range(3)]].tolist(),
            "triangle_count":len(mesh.faces),
        } for name,mesh in detail.items()
    },
    "stations_m":stations.tolist(),"offsets_m":dips.tolist(),"all_hits":results,
}
(HERE/'apron-ownership.json').write_text(json.dumps(data,indent=2)+'\n')
