"""Decode an offline render excerpt from exact native Roblox payloads."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial

from benchmark_native import geometry_columns, load_place, once, read
from build_pilot import BENCH

place = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
meta, recipe, blobs, images, _ = load_place(place)
origin = np.array([783.0683062573597,57.,405.1282866519269])
scale = meta["metersPerStud"]
frozen = json.loads(Path("build/oxford-surveyed-ledge/cameras.json").read_text())[0]
shots={"Oxford parking facade": (np.asarray([frozen["eye"],frozen["target"]])+origin,49)}
decoded_textures = {}
for key, dimensions in meta["images"].items():
    decoded_textures[key] = Image.frombytes("RGBA",tuple(dimensions),images[key])
materials = {}
templates = {}
for name,(pair,fov) in shots.items():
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
                roughness=decoded_textures[maps["RoughnessMap"]].getchannel(0)
                metalness=decoded_textures[maps["MetalnessMap"]].getchannel(0)
                packed_size=tuple(np.maximum(roughness.size,metalness.size))
                occlusion=Image.new("L",packed_size,255)
                kwargs_material["metallicRoughnessTexture"]=Image.merge(
                    "RGB",(occlusion,roughness.resize(packed_size),metalness.resize(packed_size)))
                materials[material_id]=PBRMaterial(doubleSided=entry["doubleSided"],roughnessFactor=1.0,
                                                   metallicFactor=1.0,**kwargs_material)
            flat_uv=uv.reshape(-1,2).copy()
            flat_uv[:,1]=1-flat_uv[:,1]
            kwargs["visual"]=trimesh.visual.TextureVisuals(uv=flat_uv,material=materials[material_id])
        if colors:
            # Native packed colors are in linear light, which is also glTF COLOR_0 space.
            kwargs["vertex_colors"]=colors[0].reshape(-1,4).copy()
        return trimesh.Trimesh(v,idx,vertex_normals=normals.reshape(-1,3),process=False,**kwargs)
    for entry in meta["meshes"]:
        node=entry["node"]
        if entry.get("collisionProxy"):continue
        if node.startswith("Kit-"):
            if node not in templates: templates[node]=mesh_for(entry)
            continue
        center=np.asarray(entry["center"])*scale
        context = 36
        if np.linalg.norm(center[[0,2]]-target[[0,2]])>context: continue
        scene.add_geometry(mesh_for(entry),node_name=entry["key"],geom_name=entry["key"])
    for item in recipe["modules"]:
        p=np.asarray(item["xyz"])
        if np.linalg.norm(p[[0,2]]-target[[0,2]])>36:continue
        key="Kit-"+item["kit"]
        scene.geometry[key]=templates[key]
        scene.graph.update(frame_to=item["id"],matrix=BENCH["instance_transform"](item),geometry=key)
    scene.export(dest/(name+".glb"))
    (dest/(name+".json")).write_text(__import__('json').dumps(dict(eye=(eye/scale).tolist(),target=(target/scale).tolist(),fov=fov)))
    print(name,len(scene.geometry),flush=True)
