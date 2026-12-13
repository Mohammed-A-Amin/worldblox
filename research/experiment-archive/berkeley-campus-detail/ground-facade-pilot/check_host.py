from collections import defaultdict
from pathlib import Path
import base64,json
import numpy as np
from shapely import STRtree
import trimesh
from audit_native_walls import streamed_values, read_manifest
from benchmark_native import geometry_columns, once
from facade_detail import cut_openings
from ground_photo_facades import BANCROFT,read,recorded_geometry

b=Path("build/berkeley-campus-detail/refined")
place=once(b)
r=read(BANCROFT)
origin=np.asarray(read_manifest(b)["assembled_origin_east_up_south_m"])
edge=read(Path('build/wall-observability/edges.json'))["features"][r["edge"]]
frame,scope,meshes,receipt=recorded_geometry(r,edge,origin)
_,text=next(streamed_values(place,{"manifest"})); meta=json.loads(text)
keys={m['key']:m for m in meta['meshes'] if m['node'].startswith('Collision-r02_c04_w24024508_')}
chunks=defaultdict(list)
for (_,key,chunk), value in streamed_values(place,{"Geometry"},keys=keys):
 chunks[key].append((chunk,value))
print("keys",[(v['node'],v['faces']) for v in keys.values()])
for key,row in keys.items():
 raw=base64.b64decode("".join(v for _,v in sorted(chunks[key])),validate=True)
 pos=geometry_columns(row,raw)[0].astype(float)
 verts=((pos+row["center"])*.28).reshape(-1,3)
 mesh=trimesh.Trimesh(vertices=verts,faces=np.arange(len(verts)).reshape(-1,3),process=False)
 _,area=cut_openings(mesh,np.eye(4),[(frame,[scope],STRtree([scope]))])
 print(row["node"],"raw host cut area",area,"target",scope.area)
