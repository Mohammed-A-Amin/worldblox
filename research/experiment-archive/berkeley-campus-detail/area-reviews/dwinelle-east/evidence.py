from pathlib import Path
import json
import numpy as np
import shapely
from returns_fit import extract
from worldblox.grid import Grid
D=Path(__file__).parent
P=D.parents[1]/'ground-photo-campus-v20-verified/Rebuilt/geometry/manifest.json'
m=json.loads(P.read_bytes()); grid=Grid(m['bounds_wsen'])
cache=json.loads(Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json').read_bytes())['elements']
objects={(r['type'],r['id']):r for r in cache}
def project(i):
 n=objects['node',i]
 return np.asarray(grid.project(n['lon'],n['lat']))
s=project(260544782); end=project(260544781)
u=(end-s)/np.linalg.norm(end-s)
v=np.array([u[1],-u[0]])
stations=[0,np.linalg.norm(end-s)]
door=project(12198278630)
plazastair=project(12198278632)
footway=project(9531600068)
print('location',s,u,v,'length',stations[1], 'entry station/east depth',(door-s)@u,(door-s)@v,flush=True)
f=shapely.Polygon([s-3*u-3*v,s+45*u-3*v,s+45*u+12*v,s-3*u+12*v])
for name,ds in [('primary','CA_AlamedaCo_3_2021'),('older','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
 p=extract(grid,f,ds,classes=(1,2,6)); delta=p[:,:2]-s
 local=np.c_[delta@u,p[:,2],delta@v,p[:,3:]]
 np.save(D/f'{name}.npy',local)
 print(name,len(p),flush=True)
 ps,h,dep=local[:,:3].T
 sel=(ps>7)&(ps<35)&(dep>.05)&(dep<2.4)
 for y in np.arange(79,103,.25):
  keep=sel&(abs(h-y)<.125)
  if keep.sum()>2:
   print(round(y,2),keep.sum(),np.round(np.quantile(local[keep][:,:3],[.1,.5,.9],axis=0),3).tolist(),flush=True)
out={'start':s.tolist(),'end':end.tolist(),'along':u.tolist(),'outward':v.tolist(),
     'plaza_stair_top':door.tolist(),'plaza_stair_bottom':plazastair.tolist(),'north_ramp_top':footway.tolist()}
(D/'frame.json').write_text(json.dumps(out,indent=2)+'\n')
