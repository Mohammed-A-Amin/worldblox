import base64
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import trimesh
from benchmark_native import geometry_columns,once
from audit_native_walls import streamed_values
from native_surveyed_eaves import from_triangles

D=Path(__file__).parent
prefix='r00_c04_w24025437'
base=D.parents[1]/'ground-photo-campus-v18-verified'
p=once(base)
meta=json.loads(p.with_name('conversion.json').read_bytes())
origin=np.asarray(json.loads((base/'Rebuilt/geometry/manifest.json').read_bytes())['assembled_origin_east_up_south_m'])
arch=json.loads((D.parent/'53/review.json').read_bytes())['frame']
start, a, d=(np.asarray(arch[k]) for k in ('station_zero_east_south_m','axis_east_south_m','outward_east_south_m')) if 'axis_east_south_m' in arch else (np.asarray(arch[k]) for k in ('station_zero_east_south_m','axis_east_south','outward_east_south'))
def local(xyz):
 dx=xyz[..., [0,2]]-start
 return np.stack((dx@a,xyz[...,1],dx@d),axis=-1)
keys={r['key']:r for r in meta['meshes'] if prefix in r['node'] or (r['node'].startswith(('r00_c03_','r00_c04_','r01_c03_','r01_c04_')) and (r['node'].endswith('_ground') or any(s in r['node'] for s in ['_pavers_','_asphalt_','_brick_','_concrete_'])))}
blobs=defaultdict(list)
for (_,k,z),v in streamed_values(p,{'Geometry'},keys=keys): blobs[k].append((z,v))
parts=[]
for k,r in keys.items():
 b=base64.b64decode(''.join(v for _,v in sorted(blobs[k])),validate=True)
 x=local((geometry_columns(r,b)[0]+r['center'])*.28+origin)
 if prefix in r['node']:
  print(k,r['node'],np.quantile(x.reshape(-1,3),[0,.5,1],axis=0),flush=True)
  continue
 keep=np.all(x.min(axis=1)<[22.5,96,3.],axis=1)&np.all(x.max(axis=1)>[8.4,90,-1.6],axis=1)
 if keep.any(): parts.append(x[keep])
ground=from_triangles(np.concatenate(parts))
for depth in np.arange(-1.3,2.7,.25):
 pts=np.column_stack(([10.8,12.25,13.7,16.2,18.8],np.full(5,95.),np.full(5,depth)))
 hits,ids,_=ground.ray.intersects_location(pts,np.broadcast_to([0,-1,0],pts.shape),multiple_hits=False)
 yy=np.full(5,np.nan)
 yy[ids]=hits[:,1]
 print(depth, np.round(yy,3),flush=True)
for (kind,*_),val in streamed_values(p,{'FacadeBatches','LocalFacadePlacements'}):
 rows=json.loads(val)
 for m in rows['modules'] if isinstance(rows,dict) else rows:
  if m['feature']!='w24025437':
   continue
  s,y,d0=local(np.asarray(m['xyz'])+origin)
  if 8<s<22 and 92<y<98 and -.3<d0<.4:
   print(m['id'],m['wall'],m['kit'],np.round([s,y,d0],3),flush=True)
