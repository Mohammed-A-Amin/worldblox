from pathlib import Path
import json
import numpy as np
import shapely
from returns_fit import extract
from worldblox.grid import Grid
D=Path(__file__).resolve().parent
m=json.loads((D.parents[1]/'ground-photo-campus-v20-verified/Rebuilt/geometry/manifest.json').read_bytes());grid=Grid(m['bounds_wsen'])
e=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features']['r94099-e0019']
s,u,d=(np.asarray(e[k]) for k in ('start','axis','outward'))
f=shapely.Polygon([s+38*u-2*d,s+70*u-2*d,s+70*u+19*d,s+38*u+19*d])
for n,ds in [('primary','CA_AlamedaCo_3_2021'),('older','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
 p=extract(grid,f,ds,classes=(1,2,6)); delta=p[:,:2]-s
 p=np.c_[delta@u,p[:,2],delta@d,p[:,3:]]
 np.save(D/f'{n}.npy',p)
 print(n,len(p),flush=True)
 for dep in np.arange(.5,16,.25):
  res=[]
  for c in (44,45,46,49,51,53.4,55,58,60,61,62,63):
   t=p[(abs(p[:,0]-c)<.6)&(abs(p[:,2]-dep)<.13)&(p[:,1]>69)&(p[:,1]<76)]
   if len(t)>3: res.append(round(np.median(t[:,1]),2))
   else:res.append(None)
  print(dep,res,flush=True)
