from pathlib import Path
import numpy as np
import trimesh
from grade_native_crossings import *
from worldblox.campus_building_grade import _world_mesh
root=Path('../..')
f=root/'build/berkeley-native-p516'
packed=load_place(once(f)); origin=np.asarray(read(f/'Rebuilt/geometry/manifest.json')['assembled_origin_east_up_south_m'])
p=np.load(root/'build/berkeley-ring-continuous/w1365665765-probes.npy')
mid=p[:,[0,2]].mean(axis=0)
try_mesh=local_meshes(f,mid,54,('r6411209',),packed)['r6411209'];try_mesh.merge_vertices()
b=root/'build/berkeley-seating-confined'
c=root/'build/berkeley-ring-continuous-tiles'
def load(folder):
 m=read(folder/'manifest.json'); s=trimesh.load_scene(folder/'campus.glb',process=False)
 names=[n for n in s.graph.nodes_geometry if 'r6411209_' in n and ('_building' in n or 'ring_trial' in n)]
 shell=_world_mesh(s,names,np.asarray(m['assembled_origin_east_up_south_m']))
 shell.merge_vertices()
 print(names,shell.is_volume,len(shell.faces),shell.bounds,flush=True)
 return shell
before,after=load(b),load(c)
print('native',len(try_mesh.faces),try_mesh.is_volume,try_mesh.bounds,flush=True)
cut=trimesh.boolean.difference([before,after],engine='manifold')
print('cut',len(cut.faces),cut.is_volume,cut.volume,cut.bounds,flush=True)
max_y=float(p[:,1].max()+1.15)
box=trimesh.creation.box(bounds=[[-1000,-1000,-1000],[3000,max_y,3000]])
cut=trimesh.boolean.intersection([cut,box],engine='manifold')
patched=trimesh.boolean.difference([try_mesh,cut],engine='manifold')
from worldblox.mapdata import load_map
from shapely import get_parts,get_coordinates,line_interpolate_point
fmap,sc,_=load_map(Grid(),root/'.cache/osm',building_passages=True)
route=next(f.centerline for f in sc.features if f.id=='w1365665765')
host=next(p for fid,p,t in fmap if fid=='r6411209')
parts=route.intersection(host.buffer(-.12))
xy=np.concatenate([get_coordinates(line_interpolate_point(x,np.linspace(.05,x.length-.05,1+int(x.length/.4)))) for x in get_parts(parts) if x.length>.1])
paths=local_meshes(f,mid,54,packed=packed)
h=mesh_heights(paths["walking"],xy)
probe=np.concatenate([np.c_[xy[:,0],h+delta,xy[:,1]] for delta in [1.1,1.65]])
floor_faces=np.flatnonzero((patched.triangles[:,:,1].max(axis=1)<max_y-.015)&(patched.face_normals[:,1]>.1))
cut_floor=mesh_heights(patched.submesh([floor_faces],append=True,repair=False),xy)
new_height=np.fmax(h,cut_floor)
with_floor=np.concatenate([np.c_[xy[:,0],new_height+delta,xy[:,1]] for delta in [1.1,1.65]])
print('paired floor',len(with_floor),int(patched.contains(with_floor).sum()), 'raised',np.count_nonzero(new_height>h+.025), 'largest_step',float(np.nanmax(abs(np.diff(new_height)))), flush=True)
print('matched',max_y,len(probe),int(try_mesh.contains(probe).sum()),int(patched.contains(probe).sum()),flush=True)
sample=shapely.get_coordinates(shapely.line_interpolate_point(route, np.arange(.25,route.length,.25)))
old=mesh_heights(try_mesh,sample)
new=mesh_heights(patched,sample)
print('overhead', int((abs(new-old)>.0005).sum()), float(np.nanmax(abs(new-old))),flush=True)
np.savez('evans-cutter.npz',vertices=cut.vertices,faces=cut.faces)
print('patched',len(patched.faces),patched.is_volume,patched.volume,patched.bounds,flush=True)
print('expected probes',len(p),try_mesh.contains(p).sum(),patched.contains(p).sum(),after.contains(p).sum(),flush=True)
