from benchmark_native import *
from hashlib import sha256
p=Path('build/berkeley-campus-detail/ground-photo-campus-v11-verified')
pkg=children_by_name(children_by_name(children_by_name(ET.parse(once(p)).getroot())['ReplicatedStorage'])['WorldbloxPreview'])
m=json.loads(pkg['manifest'].findtext('Properties/string[@name="Value"]'))
a=children_by_name(pkg['Geometry'])
def blob(k):
 return base64.b64decode(''.join(i.findtext('Properties/string[@name="Value"]') for i in a[k].findall('Item')))
o=np.array([-38.95984763,145.791])
t=np.array([-.1599824335733621,-.9871198614899535])
n=np.array([-t[1],t[0]])
wall=next(x for x in m['meshes'] if x['key']=='mesh_03819')
q=(geometry_columns(wall,blob(wall['key']))[0]+wall['center'])*.28
sel=(abs((q[:,:,[0,2]]-o)@n)<.01).all(axis=1)
print('wall',sha256(blob(wall['key'])).hexdigest(), np.unique(np.stack(((q[sel][:,:,[0,2]]-o)@t,q[sel,:,1]),axis=-1).reshape(-1,2).round(3),axis=0))
rows=[]
for b in [pkg['LocalFacadePlacements'], *children_by_name(pkg['FacadeBatches']).values()]:
 v=json.loads(b.findtext('Properties/string[@name="Value"]'))
 rows.extend(v['modules'] if isinstance(v,dict) else v)
for x in rows:
 if x.get('wall')=='w24025029-0-9': print(x['id'],round((np.array(x['xyz'])[[0,2]]-o)@t,3),round(x['xyz'][1],3),x['widthScale'])
p2=np.array([[90,193],[837,265],[837,443],[90,478]])
xy=np.array([[0,8.8],[24.51,8.8],[24.51,0],[0,0]])
A=[]; B=[]
for (u,v),(x,y) in zip(p2,xy):
 A.extend([[u,v,1,0,0,0,-x*u,-x*v],[0,0,0,u,v,1,-y*u,-y*v]]); B.extend([x,y])
H=np.r_[np.linalg.solve(A,B),1].reshape(3,3)
for label,pix in {'a_bottomL':(420,454),'a_bottomR':(519,452),'a_headL':(420,350),'a_headR':(519,349),'a_apex':(469,293),'b_bottomL':(599,447),'b_bottomR':(676,444),'b_headL':(599,350),'b_headR':(676,355),'b_apex':(637,305)}.items():
 h=H@[*pix,1]; print(label,(h[:2]/h[2]).round(3))
for along in [10.5,17.2]:
 for out in [.04,.35,.65]:
  point=o+along*t+out*n; hits=[]
  for r in m['meshes']:
   if not r['node'].startswith('r03_c05_') or not r['walkable'] or not any(s in r['node'] for s in ('ground','asphalt','concrete')): continue
   c=np.array(r['center'])*.28
   if np.max(abs(c[[0,2]]-point))>45: continue
   v=(geometry_columns(r,blob(r['key']))[0]+r['center'])*.28
   v=v[((v[:,:,[0,2]].min(axis=1)<=point)&(v[:,:,[0,2]].max(axis=1)>=point)).all(axis=1)]
   for a0,b0,c0 in v:
    mat=np.stack(((b0-a0)[[0,2]],(c0-a0)[[0,2]]),axis=1)
    if abs(np.linalg.det(mat))<1e-7:continue
    u,v=np.linalg.solve(mat,point-a0[[0,2]])
    if min(u,v,1-u-v)>=-1e-6:hits.append((round((a0+u*(b0-a0)+v*(c0-a0))[1],4),r['node'],r['key']))
  print('ground',along,out,hits)
