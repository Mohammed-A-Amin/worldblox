"""Apply a photo-sampled matte material only to vertical faces on a measured footprint edge."""
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image

from research.berkeley.roofer.assemble import glb


def finish(base,manifest_path,edge,photo,out):
    evidence=json.loads(edge.read_text())
    a,b=map(np.array,[evidence['a'],evidence['b']])
    direction=(b-a)/np.linalg.norm(b-a)
    normal=np.array(evidence['normal'])
    m=json.loads(manifest_path.read_bytes())
    model=base/'campus.glb'
    scene=trimesh.load_scene(model,process=False)
    name,=[n for n in scene.graph.nodes_geometry if '_w24025048_' in n and n.endswith('_building')]
    t,k=scene.graph[name]
    body=scene.geometry[k]
    xyz=body.triangles+np.array(m['assembled_origin_east_up_south_m'])+t[:3,3]
    st=(xyz[:,:,[0,2]]-a)@direction
    side=(xyz[:,:,[0,2]]-a)@normal
    selected=(abs(side).max(axis=1)<.03)&(st.min(axis=1)>-.04)&(st.max(axis=1)<np.linalg.norm(b-a)+.04)&(abs(body.face_normals[:,1])<.02)
    if not selected.any():raise ValueError('No wall faces')
    # Patches on the shaded shingle wall below the window band, in 900 px preview coordinates.
    im=np.asarray(Image.open(photo).convert('RGB').resize((900,449)))
    patches=[(219,233,230,241),(250,220,261,228),(316,212,327,222)]
    rgb=np.median(np.vstack([im[y:Y,x:X].reshape(-1,3) for x,y,X,Y in patches]),axis=0)/255
    linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    tree,raw=glb.GLB_TOOLS['read_glb'](model)
    raw=bytearray(raw)
    node=next(n for n in tree['nodes'] if n.get('name')==name)
    defs=tree['meshes'][node['mesh']]['primitives']
    prim,=defs
    new=dict(prim)
    for part,mask in [(prim,~selected),(new,selected)]:
        part['indices']=glb.append_accessor(tree,raw,body.faces[mask].ravel(),'SCALAR')
    new['material']=len(tree['materials'])
    tree['materials'].append(dict(name='Photo-sampled shingle wall',pbrMetallicRoughness=dict(baseColorFactor=[*linear,1.],metallicFactor=0.,roughnessFactor=1.)))
    defs.append(new)
    tree['buffers'][0]['byteLength']=len(raw)
    out.mkdir()
    (out/'campus.glb').write_bytes(glb.GLB_TOOLS['wire_glb'](tree,raw))
    shutil.copyfile(base/'cameras.json',out/'cameras.json')
    after=trimesh.load_scene(out/'campus.glb',process=False)
    before_count=sum(len(mesh.faces) for mesh in scene.geometry.values())
    after_count=sum(len(mesh.faces) for mesh in after.geometry.values())
    assert before_count==after_count
    receipt=dict(stations_m=[float(st[selected].min()),float(st[selected].max())],faces=int(selected.sum()),area_m2=float(body.area_faces[selected].sum()),photo_srgb=(rgb*255).tolist(),patches=patches,total_faces=after_count)
    (out/'finish.json').write_text(json.dumps(receipt,indent=2));print(receipt)


if __name__=='__main__':finish(*map(Path,sys.argv[1:]))
