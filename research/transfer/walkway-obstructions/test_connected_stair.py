"""Test a surveyed stair section joined to the current gallery floor at its mapped endpoint."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import trimesh

from stair_crossing import match
from worldblox.verify import verify
sys.path.append(str(Path(__file__).resolve().parents[2]/'berkeley'/'wall-observability'))
from setback_trial import RoofAssembly,digest


def run(base,output):
    root=Path(__file__).parent
    coords={}
    owner='r01_c05'
    data=match(base,'w1381840388',owner,coords)
    rows=data['treads']
    if len(coords)!=data['count'] or len(rows)!=len(coords):raise ValueError('Ambiguous tread ownership')
    m=json.loads((base/'manifest.json').read_bytes())
    tile=next(t for t in m['tiles'] if t['id']==owner)
    scene=trimesh.load_scene(base/tile['glb'],process=False)
    node=rows[0]['owner']
    tf,key=scene.graph[node]
    off=np.array(m['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']+tf[:3,3]
    mesh=scene.geometry[key]
    assert np.allclose(tf[:3,:3],np.eye(3))
    indices={}
    for i,point in enumerate(mesh.vertices+off):
        indices.setdefault(tuple(point),[]).append(i)
    groups={i:np.array(sorted({j for p in points for j in indices[tuple(p)]})) for i,points in coords.items()}
    owned=np.concatenate(list(groups.values()))
    if len(np.unique(owned))!=len(owned):raise ValueError('Shared tread vertices')
    # Query the previous floor below the first tread, retaining other concrete.
    start=np.asarray(data['ends'][0])
    rings=[piece['mapped_covered_ring'] for f in m['features'] for piece in f['pieces']
           if 'mapped_covered_ring' in piece and piece['mapped_covered_ring']['way']=='w1365665765']
    expected=rings[0].get('terrace_consensus',{}).get('elevation_m',rows[0]['top_m'])
    floor=[]
    for name in scene.graph.nodes_geometry:
        if not (name==node or name.endswith(('_ground','_building'))):continue
        transform,k=scene.graph[name]
        obj=scene.geometry[k].copy()
        if name==node:obj.update_faces(~np.isin(obj.faces,owned).any(axis=1))
        obj.apply_transform(transform)
        obj.apply_translation(off-tf[:3,3])
        eye=[start[0],expected+.3,start[1]]
        hit,_,_=obj.ray.intersects_location([eye],[[0,-1.,0]],multiple_hits=False)
        if len(hit):floor.append(hit[0,1])
    level=max(floor)
    fits=json.loads((root/'evans-stair-profile.json').read_bytes())['fits']
    anchors={int(k):v['level_m'] for k,v in fits.items()}
    anchors[0]=level
    stations=sorted(anchors)
    heights=np.interp(np.arange(len(coords)),stations,[anchors[k] for k in stations])
    vertices=mesh.vertices.copy()
    for row in rows:
        i=row['tread']
        vertices[groups[i],1]+=heights[i]-row['top_m']
    shutil.copytree(base,output,ignore=shutil.ignore_patterns('*.png','*.jpg','verification.json'))
    for path in (output/tile['glb'],output/'campus.glb'):
        raw=RoofAssembly(path.read_bytes())
        prim,=raw.tree['meshes'][raw.nodes[node]['mesh']]['primitives']
        raw._append_vec3(prim,'POSITION',vertices)
        raw.write(path)
    result=dict(way=data['way'],gallery_anchor_m=level,levels_m=heights.tolist(),observed_treads=sorted(map(int,fits)),
                max_rise_m=float(abs(np.diff(heights)).max()))
    tile['experimental_stair_profile']=result
    tile['sha256']=digest(output/tile['glb']);campus=output/'campus.glb'
    m.update(assembly_sha256=digest(campus),assembly_bytes=campus.stat().st_size)
    (output/'manifest.json').write_text(json.dumps(m,indent=2))
    verify(output)
    eye=np.r_[start[0],level+1.6,start[1]]
    direction=(np.asarray(data['ends'][1])-start)/np.linalg.norm(np.asarray(data['ends'][1])-start)
    # View the stair from the crossing and from the exterior landing.
    exterior=np.array([*data['ends'][1]])+2*direction
    origin=m['assembled_origin_east_up_south_m']
    cameras=[dict(eye=(eye-np.r_[2*direction[0],0,2*direction[1]]-origin).tolist(),
                  target=(np.r_[start[0]+3*direction[0],heights[8],start[1]+3*direction[1]]-origin).tolist()),
             dict(eye=(np.r_[exterior[0],heights[-1]+1.6,exterior[1]]-origin).tolist(),
                  target=(eye-origin).tolist())]
    (output/'cameras.json').write_text(json.dumps(cameras))
    return result


if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
