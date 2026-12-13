import json
from pathlib import Path
import numpy as np
import shapely
from returns_fit import extract
from worldblox.grid import Grid
D=Path(__file__).resolve().parent
B=D.parents[1]/'ground-photo-campus-v21-verified'
o=json.loads((D.parent/'51/review.json').read_bytes())['extent_m']
a,u,v=(np.asarray(o[k]) for k in ('start_east_south','axis_south_to_north_east_south','outward_east_south'))
g=Grid(json.loads((B/'Rebuilt/geometry/manifest.json').read_bytes())['bounds_wsen'])
bounds=[[-9,-7],[2,-7],[2,3],[-9,3]]
f=shapely.Polygon([a+s*u+d*v for s,d in bounds])
for k, ds in [('primary','CA_AlamedaCo_3_2021'),('older','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
 p=extract(g,f,ds,classes=(1,2,6)); delta=p[:,:2]-a
 t=np.c_[delta@u,p[:,2],delta@v,p[:,3:]]
 np.save(D/(k+'.npy'),t)
 print(k,len(t))
 for s in np.arange(-7.4,0,.4):
  row=[]
  for d in np.arange(-4.4,1.2,.4):
   take=t[(abs(t[:,0]-s)<.20)&(abs(t[:,2]-d)<.2)&(t[:,1]>77)&(t[:,1]<81.9),1]
   row.append(round(np.quantile(take,.35),2) if len(take)>1 else None)
  print(round(s,2),row)
