"""Add measured-at-grade upper-floor entries to the tile and assembled exterior."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh
from door_readback import depths
from worldblox.campus_building_grade import _world_mesh
from worldblox.entrances import MappedDoor,_door_solids
from worldblox.export import linear_colors,write_json
from worldblox.verify import verify
sys.path.append(str(Path(__file__).resolve().parent.parent/'world-feature-inventory'))
from package_hedges import RoofAssembly,append_mesh,digest


def run(base,observations,out,selector=None):
    rows=json.loads(observations.read_bytes())
    manifest=json.loads((base/'manifest.json').read_bytes())
    quality=json.loads((base/'quality.json').read_bytes())
    origin=np.array(manifest['assembled_origin_east_up_south_m'])
    raw=RoofAssembly((base/'campus.glb').read_bytes())
    shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.png','*.jpg','*.log','cameras.json'))
    cameras=[];accepted=[]
    for r in manifest['tiles']:
        items=[(int(i),v) for i,v in rows.items() if v['status']=='eligible' and v['host'].startswith(r['id']+'_')]
        if not items:continue
        local=RoofAssembly((out/r['glb']).read_bytes())
        for node,v in items:
            xy,n,axis=map(np.array,(v['origin'],v['normal'],v['axis']))
            door=MappedDoor(node,xy,axis,n,v['width_m'],v['height_m'],False,False,v['door'])
            mesh=trimesh.util.concatenate(_door_solids(door,v['grade']))
            mesh.visual.vertex_colors=linear_colors(mesh.visual.vertex_colors)
            mesh.apply_translation(-origin-np.array(r['translation_in_assembled_m']))
            name=f"{r['id']}_upper_door_{node}"
            for target in (local,raw):append_mesh(target,name,mesh,r['id']+'_ground')
            r['triangles']+=len(mesh.faces);r['meshes']+=1
            quality['triangles']+=len(mesh.faces);quality['mesh_count']+=1
            accepted.append((name,v))
            eye=xy+4.5*n+axis*.5
            cameras.append(dict(eye=([eye[0],v['grade']+1.65,eye[1]]-origin).tolist(),
                                target=([xy[0],v['grade']+1.1,xy[1]]-origin).tolist()))
        local.write(out/r['glb']);r['sha256']=digest(out/r['glb'])
    raw.write(out/'campus.glb');manifest.update(assembly_sha256=digest(out/'campus.glb'),assembly_bytes=(out/'campus.glb').stat().st_size)
    sources=json.loads((base/'sources.json').read_bytes())
    source_key='deck_path_doors' if selector else 'upper_path_doors'
    sources[source_key]=dict(base=digest(base/'campus.glb'),selector=digest(selector or Path(__file__).with_name('upper_paths.py')),
        packager=digest(Path(__file__)),observations=digest(observations),doors=dict(accepted),dimensions='untagged dimensions use the existing mapped-door prior')
    for name,value in (('manifest',manifest),('quality',quality),('sources',sources),('cameras',cameras)):write_json(out/(name+'.json'),value)
    verify(out)
    scene=trimesh.load_scene(out/'campus.glb',process=False);report={}
    for name,v in accepted:
        xy,n,axis=map(np.array,(v['origin'],v['normal'],v['axis']))
        w=v['width_m'];h=v['height_m']
        offsets=np.array([-.30*w,.30*w,-w/2-.035,w/2+.035,0.])
        pos=xy+offsets[:,None]*axis+2*n
        points=np.c_[pos[:,0],v['grade']+np.array([.5*h]*4+[h+.035]),pos[:,1]]
        door=depths(_world_mesh(scene,[name],origin),points,n)
        wall=depths(_world_mesh(scene,[v['host']],origin),points,n)
        difference=door-wall
        if not np.isfinite(difference).all() or not (difference>.005).all():raise ValueError(f"Hidden frame on {name}: {difference}")
        report[name]=dict(visible_samples=5,protrusion_m=difference.tolist())
    write_json(out/'upper-door-readback.json',report)
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','observations','out'):p.add_argument(name,type=Path)
    p.add_argument('--selector',type=Path)
    run(**vars(p.parse_args()))
