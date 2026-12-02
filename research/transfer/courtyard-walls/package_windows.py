"""Build boxed reveals and recessed panes from registered plan symbols on two elevations."""
import json
from pathlib import Path
import shutil
import sys
from runpy import run_path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from worldblox.export import linear_colors,write_json
from worldblox.verify import verify

here=Path(__file__).resolve().parent
util=run_path(str(here.parent/'world-feature-inventory/package_hedges.py'))
pack,append,digest,replace=[util[k] for k in ('RoofAssembly','append_mesh','digest','set_mesh')]
base=Path('build/berkeley-campus-court-setback')
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('build/berkeley-campus-court-plan-windows')
read=lambda path:json.loads(path.read_bytes())
m,src,q=[read(base/(k+'.json')) for k in ('manifest','sources','quality')]
plan=read(Path(sys.argv[2]) if len(sys.argv)>2 else here/'plan-windows.json')
edges=read(Path('build/wall-observability/edges.json'))['features']
scene=trimesh.load_scene(base/'campus.glb',process=False)
host,=[n for n in scene.graph.nodes_geometry if '_r18934_' in n and n.endswith('_building')]
tile,=[r for r in m['tiles'] if host.startswith(r['id']+'_')]
node=tile['id']+'_court_plan_windows'
t,g=scene.graph[host];old=scene.geometry[g]
origin=np.array(m['assembled_origin_east_up_south_m']);offset=origin+t[:3,3]
cuts=[];inserts=[];probes=[];cameras=[];wall_offsets={}
side_ids={'south':29,'west':28,'east':30,'north':31}
levels={k:v for k,v in [('C',82.6),('D',85.8),('E',89.0)] if k in plan['levels']}
for side in plan['levels']['D']['walls']:
    key=f'r18934-e00{side_ids[side]}'
    e=edges[key];u=-np.array(e['axis']);n=np.array(e['outward'])
    wall_offsets[side]=[]
    start=np.array(e['start'])-u*e['length_m']
    if side in ('east','north'):
        start=np.array(e['start']);u=np.array(e['axis'])
    for level,sill in levels.items():
        for a,b in plan['levels'][level]['walls'][side]['symbols_m']:
            xy=start+u*((a+b)/2)
            ray=np.array([n[0],0,n[1]])
            center=np.array([xy[0],sill+.75,xy[1]])-offset
            hit,_,_=old.ray.intersects_location([center+3*ray],[-ray],multiple_hits=False)
            assert len(hit)==1 and np.linalg.norm(hit[0]-center)<1.75
            wall_offsets[side].append(float((hit[0]-center)@ray))
            center=hit[0]
            tangent=np.array([u[0],0,u[1]])
            def block(width,height,depth,position):
                pose=np.eye(4);pose[:3,0]=tangent;pose[:3,2]=ray;pose[:3,3]=position
                mesh=trimesh.creation.box([width,height,depth],transform=pose)
                if mesh.volume<0:mesh.invert()
                return mesh
            cuts.append(block(b-a,1.5,.34,center+.01*ray))
            pane=block(b-a-.014,1.486,.026,center-.137*ray)
            pane.visual.vertex_colors=linear_colors([[73,91,100,255]])[0]
            inserts.append(pane)
            for w,h,dx,dy in [(b-a,.05,0,.725),(b-a,.05,0,-.725),(.05,1.4,(b-a)/2-.025,0),(.05,1.4,-(b-a)/2+.025,0)]:
                trim=block(w,h,.065,center+dx*tangent+np.array([0,dy,0])-.087*ray)
                trim.visual.vertex_colors=linear_colors([[126,119,111,255]])[0]
                inserts.append(trim)
            probes.append((center,ray))
    c=start+u*(e['length_m']/2)
    def view(xy,y):return (np.array([xy[0],y,xy[1]])-origin).tolist()
    cameras.append(dict(eye=view(c+n*9+u*3,80.05),target=view(c,86.9)))
new=trimesh.boolean.difference([old,*cuts],engine='manifold')
assert new.is_volume and 0<old.volume-new.volume<50
closest,_,face=old.nearest.on_surface(new.vertices)
weights=trimesh.triangles.points_to_barycentric(old.triangles[face],closest)
rgba=old.visual.vertex_colors[old.faces[face]].astype(float)
new.visual.vertex_colors=np.rint(np.einsum('ij,ijk->ik',weights,rgba)).clip(0,255).astype('uint8')
# Aperture rims share positions with the facade, but need a shading discontinuity.
# Preserve the existing normal field away from the two cut elevations.
centroids=new.triangles_center+offset
flat=np.zeros(len(new.faces),bool)
for side in plan['levels']['D']['walls']:
    edge=edges[f'r18934-e00{side_ids[side]}']
    dif=centroids[:,[0,2]]-edge['start']
    station=dif@edge['axis']
    wall_depth=(dif@edge['outward'])-np.median(wall_offsets[side])
    flat |= (abs(wall_depth)<.3)&(station>=0)&(station<=edge['length_m'])&(abs(new.face_normals[:,1])<.99999)
normals=old.vertex_normals[cKDTree(old.vertices).query(new.triangles.reshape(-1,3))[1]].reshape(-1,3,3).copy()
normals[flat]=new.face_normals[flat,None,:]
# Horizontal reveals also require a hard edge where they meet glass and jambs.
for center,ray in probes:
    near=(np.linalg.norm(new.triangles_center-center,axis=1)<1.8)&(abs((new.triangles_center-center)@ray)<.18)
    normals[near]=new.face_normals[near,None,:]
corner_normals=normals.reshape(-1,3)
idx=np.arange(new.faces.size).reshape(-1,3)
new=trimesh.Trimesh(new.triangles.reshape(-1,3),idx,vertex_colors=new.visual.vertex_colors[new.faces.ravel()],process=False)
insert=trimesh.util.concatenate(inserts)
delta=len(new.faces)+len(insert.faces)-len(old.faces)
shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.log','*.png','*.jpg'))
for path in [out/tile['glb'],out/'campus.glb']:
    raw=pack(path.read_bytes())
    prim,=raw.tree['meshes'][raw.nodes[host]['mesh']]['primitives']
    normals=prim['attributes'].pop('NORMAL',None)
    replace(raw,host,new)
    raw._append_vec3(prim,'NORMAL',corner_normals)
    append(raw,node,insert,host);raw.write(path)
actual=trimesh.load_scene(out/'campus.glb',process=False)
depths=[]
for center,ray in probes:
    depths_at=[]
    for name in (host,node):
        mesh=actual.geometry[actual.graph[name][1]]
        hit,_,_=mesh.ray.intersects_location([center+ray],[-ray],multiple_hits=False)
        assert len(hit)==1
        depths_at.append(float((center-hit[0])@ray))
    depths.append(depths_at)
np.testing.assert_allclose(depths,np.broadcast_to([.16,.124],(len(depths),2)),atol=.001,rtol=0)
tile.update(triangles=tile['triangles']+delta,meshes=tile['meshes']+1,sha256=digest(out/tile['glb']))
m.update(assembly_sha256=digest(out/'campus.glb'),assembly_bytes=(out/'campus.glb').stat().st_size)
q.update(triangles=q['triangles']+delta,mesh_count=q['mesh_count']+1,largest_mesh_triangles=max(q['largest_mesh_triangles'],len(new.faces),len(insert.faces)))
report=dict(openings=len(probes),added_triangles=delta,level_sills_assumed_navd88_m=list(levels.values()),height_assumed_m=1.5,
    depth_range_shell_pane_m=[np.min(depths,axis=0).tolist(),np.max(depths,axis=0).tolist()],plan_digest=plan['source_sha256'],
    base_sha256=digest(base/'campus.glb'),assumptions='Vertical level registration, opening height, frame section, color and recess depth.')
src['courtyard_plan_trial']=report
for k,v in [('manifest',m),('sources',src),('quality',q),('court-plan-grade',report),('cameras',cameras)]:write_json(out/(k+'.json'),v)
verify(out);print(report)
