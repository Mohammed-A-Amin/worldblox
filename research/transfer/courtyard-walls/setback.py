"""Evaluate a one-wall courtyard setback in the complete campus export."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import trimesh
from shapely.geometry import LineString

from worldblox.grid import Grid
from worldblox.export import write_json
from worldblox.verify import verify

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'berkeley/wall-observability'))
from setback_trial import fit_wall, RoofAssembly, set_mesh, digest
from planes import LocalGround, samples
sys.path.insert(0,str(root/'transfer/return-roofs'))
from returns_fit import extract

base=Path('build/berkeley-campus-court-crowns')
out=Path('build/berkeley-campus-court-setback')
records=json.loads(Path('build/wall-observability/edges.json').read_bytes())
key='r18934-e0030'
edge=records['features'][key]
plane=json.loads((root/'berkeley/wall-observability/primary_lidar-planes.json').read_bytes())['results'][key]
manifest,sources,quality=[json.loads((base/(k+'.json')).read_bytes()) for k in ('manifest','sources','quality')]
assert records['map']==sources['map']['responses_sha256']
scene=trimesh.load_scene(base/'campus.glb',process=False)
name,=[n for n in scene.graph.nodes_geometry if '_'+edge['parent']+'_' in n and n.endswith('_building')]
transform,geom=scene.graph[name]
offset=np.asarray(manifest['assembled_origin_east_up_south_m'])+transform[:3,3]
old=scene.geometry[geom]
new=fit_wall(old,offset,edge,plane)
assert new is not None
delta=len(new.faces)-len(old.faces)
shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.log','*.png','*.jpg'))
row,=[r for r in manifest['tiles'] if name.startswith(r['id']+'_')]
for path in (row['glb'],'campus.glb'):
    assembly=RoofAssembly((base/path).read_bytes())
    primitive,=assembly.tree['meshes'][assembly.nodes[name]['mesh']]['primitives']
    normal=primitive['attributes'].pop('NORMAL',None)
    set_mesh(assembly,name,new)
    if normal is not None:assembly._append_vec3(primitive,'NORMAL',new.vertex_normals)
    assembly.write(out/path)
row.update(triangles=row['triangles']+delta,sha256=digest(out/row['glb']))
manifest.update(assembly_sha256=digest(out/'campus.glb'),assembly_bytes=(out/'campus.glb').stat().st_size)
quality.update(triangles=quality['triangles']+delta,largest_mesh_triangles=max(quality['largest_mesh_triangles'],len(new.faces)))
after=trimesh.load_scene(out/'campus.glb',process=False)
new=after.geometry[after.graph[name][1]]
tile=trimesh.load_scene(out/row['glb'],process=False)
np.testing.assert_array_equal(tile.geometry[tile.graph[name][1]].triangles,new.triangles)


def residual(mesh,p):
    xz=np.array(edge['start'])+p[:,0,None]*edge['axis']+4*np.array(edge['outward'])
    starts=np.column_stack((xz[:,0],p[:,3],xz[:,1]))-offset
    nx,nz=edge['outward']
    loc,idx,_=mesh.ray.intersects_location(starts,np.tile([-nx,0,-nz],(len(p),1)),multiple_hits=False)
    result=np.full(len(p),np.nan)
    result[idx]=(4-np.linalg.norm(loc-starts[idx],axis=1))-p[idx,1]
    return result

report={}
for label,f in records['flights'].items():
    with np.load(Path('build/wall-observability')/(label+'.npz')) as raw:
        p,_=samples(raw[key],edge,LocalGround(Grid(),f['dataset']))
    v=np.stack([residual(mesh,p) for mesh in (old,new)],axis=1)
    paired=np.isfinite(v).all(axis=1)
    report[label]=dict(samples=len(p),paired=int(paired.sum()),mae_m=np.abs(v[paired]).mean(axis=0).tolist(),
        points_within_15cm=(np.abs(v[paired])<=.15).sum(axis=0).tolist())
# Count independent acquisition strips that see the inset across both horizontal halves.
start=np.array(edge['start']);axis=np.array(edge['axis']);outward=np.array(edge['outward'])
line=LineString([start,start+axis*edge['length_m']])
f=records['flights']['primary_lidar']
raw=extract(Grid(),line.buffer(3),f['dataset'],point_source_ids=True)
along=(raw[:,:2]-start)@axis
depth=(raw[:,:2]-start)@outward
keep=(along>=2)&(along<edge['length_m']-2)&(raw[:,2]>=80)&(raw[:,2]<86)&(raw[:,3]==1)&(raw[:,4]==1)
strips={}
for strip in np.unique(raw[keep,5]):
    sel=keep&(raw[:,5]==strip)
    hits=sel&(abs(depth-(plane['offset_m']+plane['slope']*(along-plane['mid_m'])))<.15)
    strips[int(strip)]=dict(total=int(sel.sum()),inliers=int(hits.sum()),supported_metre_bins=int(len(np.unique(np.floor(along[hits])))))
report.update(strip_support=strips,feature=name,wall=key,setback_m=-plane['offset_m'],new_triangles=delta,
               source_sha256=manifest['assembly_sha256'],assumed_lip_m=.18,base_sha256=digest(base/'campus.glb'))
sources['courtyard_setback_trial']=report
for k,obj in [('manifest',manifest),('quality',quality),('sources',sources),('court-wall-grade',report)]:write_json(out/(k+'.json'),obj)
verify(out)
# Aim across the courtyard at the inset, with a second camera looking along it.
center=start+axis*edge['length_m']*.5
g=LocalGround(Grid(),f['dataset'])(np.array([center+1.5*outward]))[0]
origin=np.array(manifest['assembled_origin_east_up_south_m'])
def camera(eye,target,eye_h,target_h):
    return {k:(np.array([pt[0],g+h,pt[1]])-origin).tolist() for k,pt,h in [('eye',eye,eye_h),('target',target,target_h)]}
write_json(out/'cameras.json',[camera(center+7*outward,center,1.65,5.5),
                              camera(center-10*axis+1.8*outward,center+7*axis,1.65,4.)])
print(json.dumps(report))
