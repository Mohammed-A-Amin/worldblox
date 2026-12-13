"""Decode an offline render excerpt from exact native Roblox payloads."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial

from benchmark_native import geometry_columns, load_place, once, read
from build_pilot import BENCH

folder = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
meta, recipe, blobs, images, _ = load_place(once(folder))
manifest = read(folder/"Rebuilt/geometry/manifest.json")
origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
scale = meta["metersPerStud"]
refs = read(Path("research/berkeley/p516-review.json"))["camera_readback"]["views"]
shots = {item["label"].split(" ",1)[1]:item["ground_eye_and_target_abs_m"]
         for item in refs if item["label"] in {"After Campanile","After Wheeler"}}
shots["South Hall"] = [[779.0,94.2,445.3],[744.3,98.0,446.5]]
gate = read(Path("build/sather-gate-survey/frame.json"))
c = np.asarray(gate["center"]); a = np.asarray(gate["axis"])
eye = c+18*a
shots["Sather Gate"] = [[eye[0],91.1,eye[1]],[c[0],93.5,c[1]]]
decoded_textures = {}
for key, dimensions in meta["images"].items():
    decoded_textures[key] = Image.frombytes("RGBA",tuple(dimensions),images[key])
materials = {}
templates = {}
for name,pair in shots.items():
    eye,target = np.asarray(pair) - origin
    scene = trimesh.Scene()
    def mesh_for(entry):
        pos,normals,uv,*colors = geometry_columns(entry,blobs[entry["key"]])
        v=(pos.astype(float).reshape(-1,3)+entry["center"])*scale
        idx=np.arange(len(v)).reshape(-1,3)
        kwargs={}
        if entry["maps"]:
            material_id=tuple(sorted(entry["maps"].items()))
            if material_id not in materials:
                maps=entry["maps"]
                kwargs_material={}
                if key:=maps.get("ColorMap"):
                    kwargs_material["baseColorTexture"]=decoded_textures[key]
                if key:=maps.get("NormalMap"):
                    kwargs_material["normalTexture"]=decoded_textures[key]
                materials[material_id]=PBRMaterial(doubleSided=entry["doubleSided"],roughnessFactor=.86,**kwargs_material)
            flat_uv=uv.reshape(-1,2).copy()
            flat_uv[:,1]=1-flat_uv[:,1]
            kwargs["visual"]=trimesh.visual.TextureVisuals(uv=flat_uv,material=materials[material_id])
        if colors:
            rgba=colors[0].reshape(-1,4)
            rgb=rgba[:,:3].astype(float)/255
            rgba=rgba.copy()
            rgba[:,:3]=np.rint(np.where(rgb<.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)*255).clip(0,255).astype("u1")
            kwargs["vertex_colors"]=rgba
        return trimesh.Trimesh(v,idx,vertex_normals=normals.reshape(-1,3),process=False,**kwargs)
    for entry in meta["meshes"]:
        node=entry["node"]
        if entry.get("collisionProxy"):continue
        if node.startswith("Kit-"):
            if node not in templates: templates[node]=mesh_for(entry)
            continue
        center=np.asarray(entry["center"])*scale
        if np.linalg.norm(center[[0,2]]-target[[0,2]])>208: continue
        scene.add_geometry(mesh_for(entry),node_name=entry["key"],geom_name=entry["key"])
    for item in recipe["modules"]:
        p=np.asarray(item["xyz"])
        if np.linalg.norm(p[[0,2]]-target[[0,2]])>116:continue
        key="Kit-"+item["kit"]
        scene.geometry[key]=templates[key]
        scene.graph.update(frame_to=item["id"],matrix=BENCH["instance_transform"](item),geometry=key)
    scene.export(dest/(name+".glb"))
    (dest/(name+".json")).write_text(__import__('json').dumps(dict(eye=(eye/scale).tolist(),target=(target/scale).tolist())))
    print(name,len(scene.geometry),flush=True)
