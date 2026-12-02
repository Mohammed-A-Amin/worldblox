"""Restore the mapped wall palette on vertical outline triangles of a frozen region export."""
import argparse
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import shapely
import trimesh
from worldblox.export import linear_colors,split_corner_colors,write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.verify import verify
sys.path.append(str(Path(__file__).resolve().parents[2]/"berkeley/wall-observability"))
from setback_trial import RoofAssembly,set_mesh,digest


def run(base,out):
    m=json.loads((base/'manifest.json').read_bytes())
    buildings,_,sources=load_map(Grid(m['bounds_wsen']),Path('.cache/osm'))
    evidence=json.loads((base/'sources.json').read_bytes())
    assert sources['responses_sha256']==evidence['map']['responses_sha256']
    tagged={fid:(poly,t) for fid,poly,t in buildings if t.get('building:material')=='concrete' and not t.get('building:colour')}
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    assembly=RoofAssembly((base/'campus.glb').read_bytes())
    shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.png','*.jpg','*.log'))
    result={}
    for tile in m['tiles']:
        local=None
        for node in scene.graph.nodes_geometry:
            if not node.startswith(tile['id']+'_'):continue
            t,g=scene.graph[node];mesh=scene.geometry[g].copy()
            if '_upper_door_' in node:
                mesh.visual.vertex_colors=linear_colors(mesh.visual.vertex_colors)
            elif node.endswith('_building'):
                matches=[fid for fid in tagged if '_'+fid+'_' in node]
                if not matches:continue
                poly,tags=tagged[matches[0]]
                offset=np.array(m['assembled_origin_east_up_south_m'])+t[:3,3]
                xy=mesh.vertices[:,[0,2]]+offset[[0,2]]
                outer=shapely.distance(poly.boundary,shapely.points(xy))<.25
                eligible=(abs(mesh.face_normals[:,1])<.01)&outer[mesh.faces].all(axis=1)
                if not eligible.any():continue
                colors=mesh.visual.vertex_colors[mesh.faces].copy()
                concrete=linear_colors([[183,181,171,255]])[0]
                result[node]=dict(triangles=int(eligible.sum()),prior_mixed=int(np.any(colors[eligible]!=concrete,axis=(1,2)).sum()),linear_rgba=concrete.tolist())
                colors[eligible]=concrete
                mesh=split_corner_colors(mesh,colors)
            else:continue
            if local is None:local=RoofAssembly((base/tile['glb']).read_bytes())
            for target in (local,assembly):
                primitive,=target.tree['meshes'][target.nodes[node]['mesh']]['primitives']
                normal=primitive['attributes'].pop('NORMAL',None)
                set_mesh(target,node,mesh)
                if normal is not None:target._append_vec3(primitive,'NORMAL',mesh.vertex_normals)
        if local:
            local.write(out/tile['glb']);tile['sha256']=digest(out/tile['glb'])
    assembly.write(out/'campus.glb')
    m.update(assembly_sha256=digest(out/'campus.glb'),assembly_bytes=(out/'campus.glb').stat().st_size)
    evidence['tagged_wall_palette']=dict(base=digest(base/'campus.glb'),program=digest(Path(__file__)),walls=result)
    write_json(out/'manifest.json',m);write_json(out/'sources.json',evidence)
    verify(out);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
