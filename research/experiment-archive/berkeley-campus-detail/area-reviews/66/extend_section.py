from pathlib import Path
import json
import numpy as np
from points import extract
from worldblox.grid import Grid

out=Path(__file__).parent
data=out.parents[1]/'ground-photo-campus-v12-verified/Rebuilt/geometry'
manifest=json.loads((data/'manifest.json').read_bytes())
source=json.loads((data/'sources.json').read_bytes())
observation=Path('build/wall-observability/edges.json')
eid='w24025438-e0001'
edge=json.loads(observation.read_bytes())['features'][eid]
start, axis, outward = (np.asarray(edge[k]) for k in ('start','axis','outward'))
station_shift=5
recenter=start-station_shift*axis
horizontal=np.array([recenter+distance*axis+offset*outward for distance in [0,edge['length_m']+2*station_shift] for offset in [-3,3]])
crop={**edge,'start':recenter.tolist(),'length_m':edge['length_m']+2*station_shift,
      'bounds':[*horizontal.min(axis=0),*horizontal.max(axis=0)]}
grid=Grid(manifest['bounds_wsen'],manifest['tile_size_m'])
extract('berkeley',Path('.cache'),out/'full-width',selection=(grid,{eid:crop},{'station_origin_shift_m':station_shift},source))
z=-5
for label in ['primary_lidar','evaluation_only_lidar']:
 name=out/'full-width'/f'{label}.npz'
 with np.load(name) as values: points=values[eid]
 points[:,0]-=station_shift
 np.save(name.with_suffix('.npy'),points)
 s,d,y,classification,first,n=points.T
 keep=((classification==6)|((classification==1)&(first==1)&(n==1)))&(d>=-1.8)&(d<=-.45)&(y>=107.35)&(y<=107.75)
 print(label,'cornice',len(y[keep]),'station min/max',float(s[keep].min()),float(s[keep].max()),flush=True)
 for a in np.arange(-3,40,.5):
  ids=keep&(s>=a)&(s<a+.5)
  if ids.any() and (a<4 or a>31): print(a,len(y[ids]), np.round(np.quantile(y[ids],[0,.5,1]),3),flush=True)
