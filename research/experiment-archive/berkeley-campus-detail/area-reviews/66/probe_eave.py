from pathlib import Path
import json,base64
from collections import defaultdict
import numpy as np
from audit_native_walls import streamed_values
from benchmark_native import geometry_columns,once
from native_surveyed_eaves import from_triangles,points

home=Path(__file__).resolve().parent
region=home.parents[1]/'ground-photo-campus-v12-verified'
place=once(region)
edges=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features']
edge=edges['w24025438-e0001']
origin=np.array(json.loads((region/'Rebuilt/geometry/manifest.json').read_bytes())['assembled_origin_east_up_south_m'])
source=json.loads(place.with_name('conversion.json').read_bytes())
rows={r['key']:r for r in source['meshes'] if '_w24025438_' in r['node']}
blobs=defaultdict(list)
for (_,key,chunk),blob in streamed_values(place,{'Geometry'},keys=rows):
 blobs[key].append((chunk,blob))
native={}
for key,row in rows.items():
 b=base64.b64decode(''.join(p for _,p in sorted(blobs[key])),validate=True)
 corners=geometry_columns(row,b)[0]
 native[row['node']]=(corners+row['center'])*.28+origin
print(list(native),flush=True)
native_roof=from_triangles(np.concatenate([v for k,v in native.items() if k.endswith('-roof-finish')]))
x=np.arange(.5,36,.5)
for d in [-.55,-.75,-1.0,-1.40,-1.70,-1.90]:
 probes=points(edge,x,np.full(x.shape,d),np.full(x.shape,110.0))
 hp,i,_=native_roof.ray.intersects_location(probes,np.broadcast_to([0,-1,0],probes.shape),multiple_hits=False)
 print('roof depth',d,'n=',len(i),'y',np.round(np.quantile(hp[:,1],[0,.1,.5,.9,1]),4),'span',x[i].min(),x[i].max(),flush=True)
for label in ['primary_lidar','evaluation_only_lidar']:
 a=np.load(home/'full-width'/f'{label}.npy')
 s,d,y,c,f,n=a.T
 keep=((c==6)|((c==1)&(f==1)&(n==1)))&(s>=.50)&(s<36.25)
 print(label,flush=True)
 for j in range(-20,-3):
  filt=keep&(d>=.10*j)&(d<.1*(j+1))&(y>=107.35)&(y<107.75)
  print(j/10,len(y[filt]),np.unique(np.floor(s[filt])).size,np.round(np.quantile(y[filt],[.1,.5,.9]),3) if filt.any() else '',flush=True)
