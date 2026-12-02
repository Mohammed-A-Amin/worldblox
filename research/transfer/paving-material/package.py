"""Apply the shared metric brick finish to the frozen campus and check both GLBs."""
import argparse
import io
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import trimesh
from worldblox import brick
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.verify import verify
sys.path.append(str(Path(__file__).resolve().parents[2]/"berkeley/wall-observability"))
from setback_trial import RoofAssembly,set_mesh,digest


def install_material(raw,materials):
    tree=raw.tree
    sampler=tree.setdefault('samplers',[])
    sample=len(sampler)
    sampler.append(dict(wrapS=10497,wrapT=10497,minFilter=9987,magFilter=9729))
    ids=[]
    for image in (materials.baseColorTexture,materials.normalTexture):
        blob=io.BytesIO();image.save(blob,format="PNG");data=blob.getvalue()
        images=tree.setdefault("images",[]);views=tree["bufferViews"];textures=tree.setdefault("textures",[])
        views.append(dict(buffer=0,byteOffset=len(raw.binary),byteLength=len(data)))
        raw.binary.extend(data+b'\0'*(-len(data)%4))
        images.append(dict(bufferView=len(views)-1,mimeType="image/png"))
        textures.append(dict(source=len(images)-1,sampler=sample));ids.append(len(textures)-1)
    mats=tree.setdefault("materials",[])
    mats.append(dict(name="Mapped brick",pbrMetallicRoughness=dict(baseColorTexture=dict(index=ids[0]),
                     metallicFactor=0,roughnessFactor=.9),normalTexture=dict(index=ids[1])))
    return len(mats)-1


def install_mesh(raw,name,mesh,index):
    work=mesh.copy();work.visual=trimesh.visual.ColorVisuals(mesh=work)
    prim,=raw.tree["meshes"][raw.nodes[name]["mesh"]]["primitives"]
    prim["attributes"].pop("NORMAL",None)
    set_mesh(raw,name,work)
    del prim["attributes"]["COLOR_0"]
    coords=mesh.visual.uv.copy();coords[:,1]=1-coords[:,1]
    raw._append_vec3(prim,"TEXCOORD_0",coords)
    raw.tree["accessors"][prim["attributes"]["TEXCOORD_0"]]["type"]="VEC2"
    prim["material"]=index


def check(scene,name,expected,original):
    actual=scene.geometry[scene.graph[name][1]]
    np.testing.assert_array_equal(actual.triangles,original.triangles)
    np.testing.assert_allclose(actual.visual.uv,expected.visual.uv,atol=.0005,rtol=0)
    for key in ("baseColorTexture","normalTexture"):
        np.testing.assert_array_equal(np.asarray(getattr(actual.visual.material,key)),np.asarray(getattr(expected.visual.material,key)))


def run(base,out):
    m,src=[json.loads((base/(k+'.json')).read_bytes()) for k in ('manifest','sources')]
    grid=Grid(m["bounds_wsen"])
    _,sc,_=load_map(grid,Path('.cache/osm'))
    samples=brick.paving_samples(grid,sc,prepare_survey(grid,Path('.cache/worldblox')))
    rgb=brick.palette(samples)
    errors={}
    for fid,observed in samples.items():
        pred=brick.palette({k:v for k,v in samples.items() if k!=fid})
        errors[fid]=[float(np.linalg.norm(np.array(p)-observed)) for p in ((160,159,148),brick.DEFAULT_RGB,pred)]
    shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.png','*.log','*.jpg'))
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    assembly=RoofAssembly((base/'campus.glb').read_bytes());material=brick.material(rgb)
    idx=install_material(assembly,material);changes={};tiles=0
    for row in m['tiles']:
        names=[n for n in scene.graph.nodes_geometry if n.startswith(row['id']+'_brick_')]
        if not names:continue
        path=out/row['glb'];raw=RoofAssembly(path.read_bytes());local_idx=install_material(raw,material)
        for n in names:
            t,k=scene.graph[n];old=scene.geometry[k]
            assert len(np.unique(old.visual.vertex_colors,axis=0))==1
            new=brick.finish(old,rgb,np.array(m["assembled_origin_east_up_south_m"])+t[:3,3])
            for target,mat in [(raw,local_idx),(assembly,idx)]:install_mesh(target,n,new,mat)
            changes[n]=(new,old)
        raw.write(path);row['sha256']=digest(path);tiles+=1
        actual=trimesh.load_scene(path,process=False)
        for n in names:check(actual,n,*changes[n])
    assembly.write(out/'campus.glb')
    actual=trimesh.load_scene(out/'campus.glb',process=False)
    for n,(mesh,old) in changes.items():check(actual,n,mesh,old)
    m.update(assembly_sha256=digest(out/'campus.glb'),assembly_bytes=(out/'campus.glb').stat().st_size)
    grade=dict(rgb=list(rgb),features=samples,per_feature_loo_rgb_distance=errors,tiles=tiles,brick_meshes=len(changes),
               faces=sum(len(old.faces) for _,old in changes.values()),assumptions="Running bond, unit size, grain, joint depth and direction are estimates.")
    src['brick_finish']=grade
    for k,obj in [('manifest',m),('sources',src),('brick-grade',grade)]:write_json(out/(k+'.json'),obj)
    verify(out);print(grade)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path);p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
