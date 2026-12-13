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
wall=groups['r03_c03_r18934_0_0_0_building-wall-finish']
for s in (9.5,10.1,10.55,11,11.55,12.3,12.6,13.,15.7,18.8,22.6,25.7,29.5,29.85,30.3,30.9,31.5,32.):
 y=np.linspace(84.9,91,62); p=np.c_[np.full(len(y),s),y,np.full(len(y),3)]
 h,ids,_=wall.ray.intersects_location(p,np.tile([0,0,-1],(len(y),1)),multiple_hits=False)
 values=np.ones(len(y),dtype=bool);values[ids]=h[:,2]<-.5
 print('column',s,np.split(y[values].round(2),np.where(np.diff(y[values])>.11)[0]+1),flush=True)
for (kind,*_),raw in streamed_values(p0 if False else once(C),{'LocalFacadePlacements','FacadeBatches'}):
 q=json.loads(raw)
 for m in q['modules'] if isinstance(q,dict) else q:
  if m.get('wall')!='r18934-0-5':continue
  a,b,c=section(np.asarray(m['xyz'])+O)
  if 9<a<32 and 84<b<92:print(m['id'],np.round([a,b,c],3),m.get('size'),m.keys())
