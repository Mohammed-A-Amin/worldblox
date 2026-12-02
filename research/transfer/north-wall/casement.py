"""Build a single photo-observed casement in an unpromoted pose trial."""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh
from research.berkeley.roofer.assemble import glb, textured_native
from worldblox.grid import Grid
from worldblox.survey import prepare_survey


def build(base,manifest,profile,estimates,out):
    info=json.loads(profile.read_bytes())
    a,b,n=map(np.array,[info[k] for k in ('a','b','normal')])
    u=(b-a)/np.linalg.norm(b-a)
    data=json.loads(manifest.read_bytes())
    origin=np.array(data['assembled_origin_east_up_south_m'])
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    name,=[n for n in scene.graph.nodes_geometry if '_w24025048_' in n and n.endswith('_building')]
    tf,k=scene.graph[name]
    original=scene.geometry[k]; offset=origin+tf[:3,3]
    observations=json.loads(estimates.read_bytes())
    if isinstance(observations,dict):
        st,top,w,h=[observations[k] for k in ("center_station","head","width","height")]
        uprights=observations["uprights"]
        rails=observations["rails"]
    else:
        rects=np.array([row['casement'] for row in observations])
        props=np.stack([rects[:,:2,0].mean(axis=1),rects[:,:2,1].mean(axis=1),
                    abs(rects[:,0,0]-rects[:,1,0]),rects[:,:2,1].mean(axis=1)-rects[:,2:,1].mean(axis=1)],axis=1)
        st,top,w,h=np.median(props,axis=0)
        uprights=[-.5,0,.5]
        rails=[0,.26,.51,1]
    mid=top-h/2
    def xyz(s,y,depth):
        xz=a+s*u+depth*n
        return np.array([xz[0],y,xz[1]])
    def box(s,y,d,width,height,thickness):
        transform=np.eye(4)
        transform[:3,:3]=np.array([[u[0],0,n[0]],[0,1,0],[u[1],0,n[1]]])
        transform[:3,3]=xyz(s,y,d)-offset
        return trimesh.creation.box([width,height,thickness],transform)
    host=original.copy()
    host.merge_vertices(merge_tex=True,merge_norm=True)
    assert host.is_volume
    recess=trimesh.boolean.difference([host,box(st,mid,-.04,w,h,.32)],engine='manifold')
    assert recess.is_volume
    wood=[]
    for pos in uprights:
        wood.append(box(st+pos*(w-.036),mid,-.04,.036,h,.08))
    # Two visible horizontal dividers; tree cover obscures the top of the panel.
    for fraction in rails:
        wood.append(box(st,mid+(fraction-.5)*(h-.035),-.045,w,.035,.07))
    glass=box(st,mid,-.156,w-.02,h-.02,.016)
    tree,raw=glb.GLB_TOOLS['read_glb'](base/'campus.glb');raw=bytearray(raw)
    node=next(x for x in tree['nodes'] if x.get('name')==name)
    shell = textured_native(original,recess)
    swatch, = np.unique(original.visual.uv[original.faces[original.face_normals[:,1]<=1e-8]].reshape(-1,2),axis=0)
    shell.visual.uv[np.repeat(abs(recess.face_normals[:,1])<.001,3)] = swatch
    glb.replace_ground(tree,raw,node,shell)
    for mesh,label,color in [(trimesh.util.concatenate(wood),'Wood sash',[.13,.084,.048]),(glass,'Recessed glass',[.13,.19,.21])]:
        mat=len(tree['materials'])
        tree['materials'].append(dict(name=label,pbrMetallicRoughness=dict(baseColorFactor=[*color,1.],roughnessFactor=.65,metallicFactor=0.)))
        attrs=dict(POSITION=glb.append_accessor(tree,raw,mesh.vertices,'VEC3'))
        tree['meshes'][node['mesh']]['primitives'].append(dict(attributes=attrs,indices=glb.append_accessor(tree,raw,mesh.faces.ravel(),'SCALAR'),material=mat))
    tree['buffers'][0]['byteLength']=len(raw);out.mkdir()
    (out/'campus.glb').write_bytes(glb.GLB_TOOLS['wire_glb'](tree,raw))
    survey=prepare_survey(Grid(data['bounds_wsen']),Path('.cache/worldblox'))
    eye=xyz(st+1,0,5.5);eye[1]=float(survey.ground(eye[0],eye[2]))+1.65
    cam=dict(eye=(eye-origin).tolist(),target=(xyz(st,mid,0)-origin).tolist())
    (out/'cameras.json').write_text(json.dumps([cam]))
    print(dict(center_station=st,width=w,height=h,rails=rails))
    return out


if __name__=='__main__':build(*map(Path,sys.argv[1:]))
