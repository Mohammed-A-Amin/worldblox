"""Package a seating experiment using the existing campus tile transforms and colors."""
import argparse
from copy import deepcopy
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from setback_trial import RoofAssembly, digest, set_mesh

from worldblox.campus_building_grade import feature_nodes
from worldblox.export import MAX_TRIANGLES, write_json
from worldblox.verify import verify


def budget_parts(mesh):
    if len(mesh.faces)<=MAX_TRIANGLES:
        return [mesh]
    import manifold3d as md
    solid=md.Manifold(md.Mesh64(np.array(mesh.vertices,dtype='d',order='C',copy=True),np.array(mesh.faces,dtype='uint64',order='C',copy=True),
        face_id=np.arange(len(mesh.faces),dtype='uint64')))
    if solid.is_empty():
        raise ValueError('Cannot split empty seating solid')
    axis=int(np.argmax(mesh.extents[[0,2]]))*2
    normal=np.eye(3)[axis]
    pieces=[]
    for half in solid.split_by_plane(normal,float(np.median(mesh.vertices[:,axis]))):
        raw=half.to_mesh64()
        sub=trimesh.Trimesh(raw.vert_properties[:,:3],raw.tri_verts,process=False)
        if not 0<len(sub.faces)<len(mesh.faces):
            raise ValueError('Seating split made no progress')
        pieces.extend(budget_parts(sub))
    return pieces


def install(raw,original,parts):
    template=raw.nodes[original]
    old_index=raw.tree['nodes'].index(template)
    for index,part in enumerate(parts):
        name=original
        if index:
            name=original.rsplit('_',2)[0]+'_'+str(index)+'_building'
            assert name not in raw.nodes
            geometry=deepcopy(raw.tree['meshes'][template['mesh']])
            geometry['name']=name
            node=deepcopy(template);node.update(name=name,mesh=len(raw.tree['meshes']))
            raw.tree['meshes'].append(geometry)
            new_index=len(raw.tree['nodes'])
            raw.tree['nodes'].append(node)
            raw.nodes[name]=node
            for parent in raw.tree['nodes']:
                if old_index in parent.get('children',[]):parent['children'].append(new_index)
            for scene in raw.tree['scenes']:
                if old_index in scene['nodes']:scene['nodes'].append(new_index)
        set_mesh(raw,name,part)


def package(source, preview, receipt, out, radial=False, covered_ring=False):
    def load(filename):
        return json.loads((source/filename).read_bytes())
    m=load('manifest.json')
    assert digest(source/'campus.glb')==m['assembly_sha256']
    base=trimesh.load_scene(source/'campus.glb',process=False)
    trial=trimesh.load_scene(preview/'campus.glb',process=False)
    owners=feature_nodes(base,m['features'],None)
    counts=json.loads(receipt.read_bytes())
    if covered_ring:
        counts={row['feature']:dict(blocks=1,way=way,bays=len(row['openings'])) for way,row in counts.items()}
    changes={}
    for fid,row in counts.items():
        if not row['blocks']:
            continue
        node,=[n for n in owners[fid] if n.endswith('_building')]
        transform,geom=base.graph[node]
        old=base.geometry[geom]
        t,g=trial.graph[fid+('_ring_trial' if covered_ring else '_tier_trial')]
        mesh=trial.geometry[g].copy()
        mesh.apply_transform(np.linalg.inv(transform)@t)
        parts=budget_parts(mesh)
        tree=cKDTree(old.vertices)
        for part in parts:
            idx=tree.query(part.vertices)[1]
            part.visual.vertex_colors=old.visual.vertex_colors[idx]
        changes[node]=parts
    out.mkdir(parents=True,exist_ok=True)
    for item in ('terrain','place_tiles.luau','scale-28m.glb','construction.json'):
        src=source/item
        if src.is_dir():shutil.copytree(src,out/item,dirs_exist_ok=True)
        else:shutil.copyfile(src,out/item)
    (out/'tiles').mkdir(exist_ok=True)
    raw=RoofAssembly((source/'campus.glb').read_bytes())
    for node,parts in changes.items():install(raw,node,parts)
    raw.write(out/'campus.glb')
    for row in m['tiles']:
        loc=row['glb']
        mods={k:v for k,v in changes.items() if k.startswith(row['id']+'_')}
        if mods:
            raw=RoofAssembly((source/loc).read_bytes())
            for node,parts in mods.items():
                install(raw,node,parts)
                row['meshes']+=len(parts)-1
                row['triangles']+=sum(len(part.faces) for part in parts)-len(base.geometry[base.graph[node][1]].faces)
            raw.write(out/loc);row['sha256']=digest(out/loc)
        else:
            shutil.copyfile(source/loc,out/loc)
    m.update(assembly_sha256=digest(out/'campus.glb'),assembly_bytes=(out/'campus.glb').stat().st_size)
    for f in m['features']:
        if f['id'] in counts and counts[f['id']]['blocks']:
            if covered_ring:
                row=counts[f['id']]
                f['experimental_covered_walk']=dict(way=row['way'],bay_intervals=row['bays'])
            else:
                f['experimental_seating_sections']=counts[f['id']]['blocks']
    write_json(out/'manifest.json',m)
    sources=load('sources.json')
    if covered_ring:
        program=Path(__file__).parent.parent/'walkway-obstructions'
        sources['experimental_covered_walk']=dict(base_sha256=digest(source/'campus.glb'),grade_sha256=digest(receipt),
            programs={name:digest(program/name) for name in ('ring_trial.py','level.py','ring_bays.py')})
    else:
        key='experimental_radial_seating' if radial else 'experimental_seating'
        sources[key]=dict(base_sha256=digest(source/'campus.glb'),grade_sha256=digest(receipt),
            generator_sha256=digest(Path(__file__).with_name('radial_trial.py' if radial else 'trial.py')),fitter_sha256=digest(Path(__file__).with_name('tier_fit.py')))
        if radial:sources[key]['arc_program_sha256']=digest(Path(__file__).with_name('radial.py'))
    write_json(out/'sources.json',sources)
    quality=load('quality.json');quality['triangles']=sum(r['triangles'] for r in m['tiles'])
    quality['mesh_count']=sum(row['meshes'] for row in m['tiles'])
    quality['largest_mesh_triangles']=max(len(mesh.faces) for mesh in trimesh.load_scene(out/'campus.glb',process=False).geometry.values())
    write_json(out/'quality.json',quality)
    verify(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','preview','receipt','out'):p.add_argument(k,type=Path)
    p.add_argument("--radial",action="store_true")
    p.add_argument("--covered-ring",action="store_true")
    a=p.parse_args();package(a.source,a.preview,a.receipt,a.out,a.radial,a.covered_ring)
