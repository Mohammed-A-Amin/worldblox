from pathlib import Path
import numpy as np
import trimesh
from benchmark_native import load_place,once,geometry_columns
from audit_native_walls import read_manifest
from worldblox.experiment import mesh_heights
p=Path('build/berkeley-campus-detail/ground-photo-campus-v18-verified'); o=np.asarray(read_manifest(p)['assembled_origin_east_up_south_m'])
m,_,b,_,_=load_place(once(p)); center=np.array([596.86491219,258.88361233])
radius=np.arange(0,5.25,.25); theta=np.arange(48)*np.pi/24
pts=(center+radius[:,None,None]*np.c_[np.cos(theta),np.sin(theta)]).reshape(-1,2)
for n in ('_stone_8','_water_9','_asphalt_0','_ground','_grass_4'):
 c=[]
 for i in m['meshes']:
  if i['node']!='r01_c04'+n:continue
  p=(geometry_columns(i,b[i['key']])[0].astype(float)+i['center'])*.28+o
  mask=((p[:,:,[0,2]].max(axis=1)>center-6)&(p[:,:,[0,2]].min(axis=1)<center+6)).all(axis=1)
  rq=np.linalg.norm(p[mask][:,:,[0,2]]-center,axis=2)
  if len(rq):print(n,'chunk',i['chunk'],'total',i['faces'],'nearby',len(rq),'facesinside3.5',int((rq<3.5).all(axis=1).sum()),'radial min-max',rq.min(),rq.max())
  c.extend(p[mask])
 if not c: continue
 xyz=np.asarray(c).reshape(-1,3); mesh=trimesh.Trimesh(xyz,np.arange(len(xyz)).reshape(-1,3),process=False)
 z=mesh_heights(mesh,pts).reshape(len(radius),-1); print(n,'hits',np.isfinite(z).sum(1),'median elevations',np.nanmedian(z,axis=1).round(3))
