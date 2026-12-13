from pathlib import Path
import numpy as np
import trimesh
import sys
from audit_native_walls import read_manifest
from benchmark_native import once,read
from worldblox.experiment import mesh_heights

root=Path('build/berkeley-campus-detail')
sys.path.insert(0,str(root/'area-reviews/47'))
from build_portal import payload_geometry
v6=root/'ground-photo-campus-v6-verified'
o=np.asarray(read_manifest(v6)['assembled_origin_east_up_south_m'])
names=('w431122954','w431122967','w1248812994','w24025036')
g=payload_geometry(once(v6),lambda n:any(id in n for id in names) or n=='r02_c06_ground')
geo=root/'area-reviews/07'
p=read(geo/'stage-placement.json'); tf=np.array(p['local_to_regional_east_up_south_m']);tf[:3,3]-=o
for n,b in g.items():
 if 'r01_' in n:
  m=b.copy().apply_transform(np.linalg.inv(tf)); m.merge_vertices(digits_vertex=5)
  print(n,len(m.faces),m.bounds.round(4).tolist(),'closed',m.is_watertight,'volume',m.volume)
  q=m.triangles;mask=(np.abs(q[:,:,2]).max(axis=1)<.3)
  print('audience plane',int(mask.sum()),np.round(q[mask].reshape(-1,3).min(axis=0),3).tolist() if mask.any() else None,np.round(q[mask].reshape(-1,3).max(axis=0),3).tolist() if mask.any() else None)
asset=trimesh.load_scene(geo/'greek-stage-local.glb',process=False)
print('Greek local',asset.bounds.round(4).tolist(),[(k,asset.geometry[v].visual.kind,len(asset.geometry[v].faces)) for k,(t,v) in ((k,asset.graph[k]) for k in asset.graph.nodes_geometry)])
pl=read(root/'area-reviews/11/cupola-placement.json');t=np.array(pl['matrix_local_to_east_up_south_m']); points=t[[0,2],3]-o[[0,2]]
xy=points+np.array([[0,0],[-1,-1],[1,1],[-1,1],[1,-1],[3,0],[-3,0],[0,3],[0,-3]])
for name in ['r02_c06_ground',*g]:
 if 'w1248812994' in name or 'w24025036' in name or name=='r02_c06_ground':
  print(name, np.round(mesh_heights(g[name],xy)+o[1],4).tolist())
