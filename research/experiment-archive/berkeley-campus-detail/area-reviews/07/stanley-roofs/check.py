import sys,json
from pathlib import Path
import numpy as np
import shapely
from audit_native_walls import read_manifest
from benchmark_native import once
here=Path(__file__).resolve().parent;root=here.parents[2]; sys.path.insert(0,str(root/'area-reviews/47'))
from build_portal import payload_geometry
build=root/'ground-photo-campus-v12-verified'; m=read_manifest(build); o=np.asarray(m['assembled_origin_east_up_south_m']); house=['w24025051.0','w473598398']; p=payload_geometry(once(build),lambda n:any(i in n for i in house));
polys={};
for id in house:
 s=next(mesh for name,mesh in p.items() if id in name and name.endswith('-roof-finish')).copy().apply_translation(o); polys[id]=shapely.union_all(shapely.polygons(s.triangles[:,:,[0,2]])); print(id,s.bounds.tolist(),polys[id].area, flush=True)
 print('base',[(k,b.bounds[:,1]+o[1]) for k,b in p.items() if id in k],flush=True)
print('overlap',polys[house[0]].intersection(polys[house[1]]).area)
for id in house:
 for role in ['primary','reference']:
  ray=np.load(f'.cache/return-roofs-campus/{id}-{role}.npy'); own=polys[id].buffer(-.75); scope=shapely.contains_xy(own,*ray[:,:2].T);
  if id==house[0]: scope &= ~shapely.intersects_xy(polys[house[1]].buffer(.20),*ray[:,:2].T)
  print(id,role,int(scope.sum()),np.quantile(ray[scope,2],[0,.1,.5,.9,1]))
