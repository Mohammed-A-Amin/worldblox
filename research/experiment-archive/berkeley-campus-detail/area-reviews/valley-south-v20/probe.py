from pathlib import Path
from collections import defaultdict
import base64,json
from benchmark_native import once,geometry_columns
from audit_native_walls import streamed_values
from native_surveyed_eaves import from_triangles
import numpy as np, trimesh
D=Path(__file__).parent; C=D.parents[1]/'ground-photo-campus-v20-verified'
p=once(C);meta=json.loads(p.with_name('conversion.json').read_bytes());obs=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features']['r94099-e0019']
O=np.array([783.0683062573597,57.,405.1282866519269]); s=np.asarray(obs['start']);u=np.asarray(obs['axis']);d=np.asarray(obs['outward'])
def section(p):
 dd=p[..., [0,2]]-s
 return np.stack((dd@u,p[...,1],dd@d),axis=-1)
names={'r03_c02_r94099_0_0_0_building-wall-finish','Collision-r03_c02_r94099_0_0_0_building'}
rows={r['key']:r for r in meta['meshes'] if r['node'] in names or (r['node'].startswith(('r03_c02_','r04_c02_','r03_c03_','r04_c03_')) and (r['node'].endswith('_ground') or any(x in r['node'] for x in ('_concrete_','_pavers_', '_stairs_', '_steps_','_footway_'))))}
raw=defaultdict(list)
for (_,k,c),v in streamed_values(p,{'Geometry'},keys=rows): raw[k].append((c,v))
groups={}
terrain=[]
for k,r in rows.items():
 b=base64.b64decode(''.join(v for c,v in sorted(raw[k])))
 values=section((geometry_columns(r,b)[0]+r['center'])*.28+O)
 if r['node'] in names:
  groups[r['node']]=from_triangles(values)
  continue
 inside=(values.min(axis=1)<[70,92,18]).all(axis=1)&(values.max(axis=1)>[38,69,-2]).all(axis=1)
 if inside.any():terrain.append(values[inside])
ground=from_triangles(np.concatenate(terrain))
s0=53.44
cross=[s0-7.2,s0-3.6,s0,s0+3.6,s0+7.2]
for depth in (.05,.35,.75,1.,1.5,2,2.5,3,3.5,4.,4.5,5,6,7,8,9,10,12,14,16):
 pts=np.array([[a,91.5,depth] for a in cross])
 hits,ids,_=ground.ray.intersects_location(pts,np.broadcast_to([0,-1,0],pts.shape),multiple_hits=False)
 values=np.full(len(pts),np.nan); values[ids]=hits[:,1]; print('floor',depth,np.round(values,4),flush=True)
for y in (75,76,77,78,78.5,79,81,83,85,87,89,90):
 for name,m in groups.items():
  eyes=np.array([[a,y,4] for a in cross]);hits,ids,_=m.ray.intersects_location(eyes,np.broadcast_to([0,0,-1],eyes.shape),multiple_hits=False)
  values=np.full(len(eyes),np.nan);values[ids]=hits[:,2]
  print('wall',name.endswith('finish'),y,np.round(values,4),flush=True)
for (kind,*_),raw in streamed_values(p,{'LocalFacadePlacements','FacadeBatches'}):
 p0=json.loads(raw)
 for m in p0['modules'] if isinstance(p0,dict) else p0:
  if m['feature']!='r94099': continue
  a,b,c=section(np.asarray(m['xyz'])+O)
  if 39<a<68 and 72<b<94 and -2<c<.55:
   print('layout',m['id'],m['wall'],m['kit'],np.round([a,b,c],3),flush=True)
