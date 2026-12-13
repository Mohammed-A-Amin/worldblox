from pathlib import Path
import json
import numpy as np
import trimesh
from benchmark_native import load_place, once, geometry_columns
from build_pilot import BENCH
from worldblox.experiment import mesh_heights

root=Path('build/berkeley-campus-detail')
feature='w185769363'
source=root/'ground-photo-campus-v6-verified'
manifest=json.loads((source/'Rebuilt/geometry/manifest.json').read_bytes())
origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
edge=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features'][feature+'-e0006']
start=np.asarray(edge['start'])-origin[[0,2]]
along,outward=map(np.asarray,(edge['axis'],edge['outward']))

def local( xyz):
    d=xyz[..., [0,2]]-start
    return np.stack((d@along, d@outward, xyz[...,1]+origin[1]),axis=-1)

def triangle_mesh(tris):
    p=np.asarray(tris).reshape(-1,3)
    return trimesh.Trimesh(p,np.arange(len(p)).reshape(-1,3),process=False)

def load_scoped():
    s=trimesh.load_scene(Path('build/campus-photo-masonry/tiles/r04_c10.glb'),process=False)
    pieces={}
    old_manifest=json.loads(Path('build/campus-photo-masonry/manifest.json').read_bytes())
    source_tile=next(t for t in old_manifest['tiles'] if t['id']=='r04_c10')
    for node in s.graph.nodes_geometry:
        if node.startswith('r04_c10_'+feature+'_observed_ledge'):
            transform,key=s.graph[node]
            pieces[node]=s.geometry[key].copy().apply_transform(transform).apply_translation(source_tile['translation_in_assembled_m'])
    assert len(pieces)==2
    return pieces

if __name__=='__main__':
    meta,recipe,blobs,_,_=load_place(once(source))
    entries={r['node']:r for r in meta['meshes']}
    def decode(node):
        m=entries[node]
        return (geometry_columns(m,blobs[m['key']])[0]+m['center'])*meta['metersPerStud']
    pieces=load_scoped()
    targets=np.array([r['location'] for r in json.loads(Path('research/transfer/walking-facades/opening-readback.json').read_bytes())])
    patch=triangle_mesh(np.concatenate([local(p.triangles)[...,[0,1,2]] for p in pieces.values()]))
    patch_y=mesh_heights(patch,targets)
    host=triangle_mesh(local(decode('r04_c10_'+feature+'_0_0_0_building-wall-finish')))
    host_y=mesh_heights(host,targets)
    print('patch',patch.bounds.tolist(),patch_y,'host',host_y,flush=True)
    for row in recipe['modules']:
        if not str(row['wall']).startswith(feature):
            continue
        tri=trimesh.transform_points(decode('Kit-'+row['kit']).reshape(-1,3),BENCH['instance_transform'](row)).reshape(-1,3,3)
        local_mesh=triangle_mesh(local(tri))
        mins,maxs=local_mesh.bounds
        if mins[0]<patch.bounds[1,0] and maxs[0]>patch.bounds[0,0] and mins[2]<patch.bounds[1,2] and maxs[2]>patch.bounds[0,2] and maxs[1]>-.1 and mins[1]<.5:
            print(row['id'],row['kit'],row['wall'], [[round(v,3) for v in edge] for edge in local_mesh.bounds], flush=True)
