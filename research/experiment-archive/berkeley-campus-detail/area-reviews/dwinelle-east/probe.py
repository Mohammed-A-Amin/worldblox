from pathlib import Path
from collections import defaultdict
import base64,json
from benchmark_native import once,geometry_columns
from audit_native_walls import streamed_values
from native_surveyed_eaves import from_triangles
import numpy as np, trimesh
D=Path(__file__).parent; C=D.parents[1]/'ground-photo-campus-v20-verified'
p=once(C);meta=json.loads(p.with_name('conversion.json').read_bytes());obs=json.loads((D/'frame.json').read_bytes())
O=np.array([783.0683062573597,57.,405.1282866519269]); s=np.asarray(obs['start']);u=np.asarray(obs['along']);d=np.asarray(obs['outward'])
def section(p):
 dd=p[..., [0,2]]-s
 return np.stack((dd@u,p[...,1],dd@d),axis=-1)
names={'r03_c03_r18934_0_0_0_building-wall-finish','Collision-r03_c03_r18934_0_0_0_building'}
rows={r['key']:r for r in meta['meshes'] if r['node'] in names or (r['node'].startswith(('r03_c03_','r03_c04_')) and (r['node'].endswith('_ground') or any(x in r['node'] for x in ('_concrete_','_pavers_'))))}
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
 inside=(values.min(axis=1)<[34,90,7.1]).all(axis=1)&(values.max(axis=1)>[8,79,-2]).all(axis=1)
 if inside.any():terrain.append(values[inside])
ground=from_triangles(np.concatenate(terrain))
s0=20.3537
cross=[s0-7.2,s0-3.6,s0,s0+3.6,s0+7.2]
for depth in (0.015,.1,.25,.4,.6,1.0,1.5,2,3,5,7):
 pts=np.array([[a,91.5,depth] for a in cross])
 hits,ids,_=ground.ray.intersects_location(pts,np.broadcast_to([0,-1,0],pts.shape),multiple_hits=False)
 values=np.full(len(pts),np.nan); values[ids]=hits[:,1]; print('floor',depth,np.round(values,4),flush=True)
for y in (85.5,86,87,88,89,90,91,92):
 for name,m in groups.items():
  eyes=np.array([[a,y,4] for a in cross]);hits,ids,_=m.ray.intersects_location(eyes,np.broadcast_to([0,0,-1],eyes.shape),multiple_hits=False)
  values=np.full(len(eyes),np.nan);values[ids]=hits[:,2]
  print('wall',name.endswith('finish'),y,np.round(values,4),flush=True)
for (kind,*_),raw in streamed_values(p,{'LocalFacadePlacements','FacadeBatches'}):
 p0=json.loads(raw)
 for m in p0['modules'] if isinstance(p0,dict) else p0:
  if m['feature']!='r18934': continue
  a,b,c=section(np.asarray(m['xyz'])+O)
  if 12<a<30 and 82<b<97 and -.4<c<.4:
   print('layout',m['id'],m['wall'],m['kit'],np.round([a,b,c],3),flush=True)
