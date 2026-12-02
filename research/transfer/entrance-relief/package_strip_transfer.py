"""Package the trial assembly with matching tile meshes and per-building provenance."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import trimesh

from magnes_eave import RoofAssembly
from worldblox.export import write_json
from hashlib import sha256

def package(base,out,report):
    rows=json.loads(report.read_bytes())
    manifest=json.loads((base/'manifest.json').read_bytes())
    scene=trimesh.load_scene(out/'campus.glb',process=False)
    features={f['id']:f for f in manifest['features']}
    changes={}
    for item in rows:
        if item.get('vertices_changed',0):
            changes.setdefault(item['node'][:7],[]).append(item)
    for f in ('quality.json','sources.json','place_tiles.luau','scale-28m.glb'):
        shutil.copyfile(base/f,out/f)
    for d in ('terrain','tiles'):
        shutil.copytree(base/d,out/d)
    for tile in manifest['tiles']:
        if tile['id'] not in changes:continue
        path=out/tile['glb'];raw=RoofAssembly(path.read_bytes())
        for item in changes[tile['id']]:
            node=item['node'];transform,key=scene.graph[node];mesh=scene.geometry[key]
            prim,=raw.tree['meshes'][raw.nodes[node]['mesh']]['primitives']
            raw._append_vec3(prim,'POSITION',mesh.vertices)
            feature=features[node.split('_')[2]]
            piece=feature['pieces'][int(node.split('_')[3])]
            elevations=mesh.vertices[np.unique(mesh.faces[mesh.face_normals[:,1]>1e-8]),1]+manifest['assembled_origin_east_up_south_m'][1]+transform[1,3]
            piece.update(min_roof_elevation_m=float(min(elevations)),max_roof_elevation_m=float(max(elevations)),
                         tested_roof_edge=dict(source='CA_AlamedaCo_3_2021',selection='longest exterior edge',modal_height_m=item['primary_level_m']))
        raw.write(path);tile['sha256']=sha256(path.read_bytes()).hexdigest()
    manifest.update(assembly_sha256=sha256((out/'campus.glb').read_bytes()).hexdigest(),assembly_bytes=(out/'campus.glb').stat().st_size)
    write_json(out/'manifest.json',manifest)

if __name__=='__main__':package(*map(Path,sys.argv[1:]))
