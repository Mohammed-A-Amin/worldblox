import json,base64
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from benchmark_native import once, geometry_columns
from audit_native_walls import streamed_values
D=Path(__file__).parent
root=D.parents[1]/'ground-photo-campus-v16-verified'
place=once(root)
origin=np.asarray(json.loads((root/'Rebuilt/geometry/manifest.json').read_bytes())['assembled_origin_east_up_south_m'])
meta=json.loads(place.with_name('conversion.json').read_bytes())
H='r01_c06_w24024503_0_0_0_building'
e=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features']['w24024503-e0002']
s0,a,n=(np.asarray(e[k]) for k in ('start','axis','outward'))
def local(xyz):
 p=xyz[..., [0,2]] - s0
 return np.stack([p@a,xyz[...,1],p@n],axis=-1)
rows={r['key']:r for r in meta['meshes'] if '_w24024503_' in r['node']}
buf=defaultdict(list)
for (kind,key,chunk),value in streamed_values(place,{'Geometry'},keys=rows):
 buf[key].append((chunk,value))
for key,row in rows.items():
 b=base64.b64decode(''.join(p for _,p in sorted(buf[key])),validate=True)
 tri=local((geometry_columns(row,b)[0]+row['center'])*.28+origin)
 d=np.median(tri[:,:,2],axis=1)
 j=(np.ptp(tri[:,:,2],axis=1)<.03)&(np.min(tri[:,:,0],axis=1)>-2)&(np.max(tri[:,:,0],axis=1)<25)
 print(key,row['node'],len(d),Counter(np.round(d[j],2)).most_common(12),flush=True)
 for k in (0,-2.475):
  mask=j&(abs(d-k)<.12)
  if mask.any(): print(k,np.quantile(tri[mask].reshape(-1,3),[0,.5,1],axis=0),flush=True)
for (kind,*_),value in streamed_values(place,{'LocalFacadePlacements','FacadeBatches'}):
 layout=json.loads(value)
 layout=layout['modules'] if isinstance(layout,dict) else layout
 selected=[m for m in layout if m['feature']=='w24024503']
 for row in selected:
  u,v,d=local(np.asarray(row['xyz'])+origin)
  if 0<u<24 and v<113 and abs(d)<.35: print(row['id'],row['wall'],row['kit'],np.round([u,v,d],3),flush=True)
