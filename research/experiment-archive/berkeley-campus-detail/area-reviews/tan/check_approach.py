import base64
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import trimesh
from benchmark_native import geometry_columns
from audit_native_walls import streamed_values
from native_tan_portico import BAYS,FLOOR,_profile,EDGE,ROOT
from native_surveyed_eaves import from_triangles

D=Path(__file__).parent/'native-preview'
place,=D.glob('*.rbxlx')
meta=json.loads(place.with_name('conversion.json').read_bytes())
edge=json.loads((ROOT/'build/wall-observability/edges.json').read_bytes())['features'][EDGE]
tx=_profile(edge)
keys={r['key']:r for r in meta['meshes'] if ((r['node'].startswith(('r01_c05_','r01_c06_','r01_c07_','r00_c06_'))
                                          and (r['node'].endswith('_ground') or any(s in r['node'] for s in ['_pavers_','_asphalt_','_brick_','_concrete_'])))
                                         or r['node'].endswith('_north_portico_brick'))}
contains=lambda x: (np.all(x.min(axis=1)<[23,108,1.5],axis=1)&np.all(x.max(axis=1)>[-.3,104,-7],axis=1))
blobs=defaultdict(list)
for (_,k,chunk),value in streamed_values(place,{'Geometry'},keys=keys):
 blobs[k].append((chunk,value))
triangles=[]
for k,row in keys.items():
 b=base64.b64decode(''.join(data for _,data in sorted(blobs[k])),validate=True)
 world=(geometry_columns(row,b)[0]+row['center'])*.28
 a=trimesh.transform_points(world.reshape(-1,3),np.linalg.inv(tx)).reshape(-1,3,3)
 if contains(a).any(): triangles.append(a[contains(a)])
m=from_triangles(np.concatenate(triangles))
x=np.array([(a+b)*.5 for a,b in BAYS])
heights={}
for d in (1.2,.6,.2,.0,-.25,-2.45,-5.0):
 s=np.column_stack([x,np.full(3,111.5),np.full(3,d)])
 pts,idx,_=m.ray.intersects_location(s,np.broadcast_to([0,-1,0],s.shape),multiple_hits=False)
 byside={int(i):float(v[1]) for i,v in zip(idx,pts)}
 heights[str(d)]=byside
 print(d,byside)
output={'threshold_apron_floor_m':FLOOR,'portico_bay_ground_rays_navd88':heights,'sample_stations_m':x.tolist()}
(D/'approach-check.json').write_text(json.dumps(output,indent=2)+'\n')
