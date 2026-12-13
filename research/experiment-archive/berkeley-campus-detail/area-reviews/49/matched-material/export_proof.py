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
edge = read(Path("build/wall-observability/edges.json"))["features"]["w24024508-e0001"]
base = np.asarray(edge["start"]) + 26.8*np.asarray(edge["axis"])
march = np.asarray(edge["outward"])
eye = base + march*45
target = base - march*.85
physics = read(Path("build/wall-observability/edges.json"))["features"]["w24024500-e0001"]
front = np.asarray(physics["start"]) + 33.7*np.asarray(physics["axis"])
out = np.asarray(physics["outward"])
historic_eye = front + out*19
historic_target = front - out*2.8
birge = read(Path("build/wall-observability/edges.json"))["features"]["w24024501-e0005"]
birge_target = np.asarray(birge["start"]) + 1.7*np.asarray(birge["axis"])
birge_eye = birge_target + 4.8*np.asarray(birge["outward"])
shots = {
    "Bancroft east": ([[eye[0],97.5,eye[1]],[target[0],101,target[1]]],46),
    "Library oblique": ([[819,144,310],[736,105,352]],42),
    "Physics South": ([[historic_eye[0],108,historic_eye[1]],[historic_target[0],112.5,historic_target[1]]],38),
    "Birge north entrance": ([[birge_eye[0],100.02,birge_eye[1]],[birge_target[0],100.02,birge_target[1]]],55),
    "Campanile block": ([[963,243,500],[789,114,348]],43),
}
shots.update({
    "Hearst Mining south": ([[873.4,109.2,166.3],[865.4,113,138.42]],57),
    "Zellerbach east": ([[599.4,84.0,692.1],[576.4,84.5,694.8]],58),
    "McCone south": ([[660.2,95.3,192.1],[655.6,97.25,176.83]],55),
    "Campbell north": ([[866.8,104.7,239.0],[870.0,105.6,251.0]],56),
    "Davis west": ([[733.1,111.2,113.1],[737.4,115.2,107.5]],56),
})
if len(sys.argv)>3:
    shots = {name: shots[name] for name in sys.argv[3:]}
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
        context = 155 if name == "Campanile block" else 78
        if np.linalg.norm(center[[0,2]]-target[[0,2]])>context: continue
        scene.add_geometry(mesh_for(entry),node_name=entry["key"],geom_name=entry["key"])
    for item in recipe["modules"]:
        p=np.asarray(item["xyz"])
        if np.linalg.norm(p[[0,2]]-target[[0,2]])>63:continue
        key="Kit-"+item["kit"]
        scene.geometry[key]=templates[key]
        scene.graph.update(frame_to=item["id"],matrix=BENCH["instance_transform"](item),geometry=key)
    scene.export(dest/(name+".glb"))
    (dest/(name+".json")).write_text(__import__('json').dumps(dict(eye=(eye/scale).tolist(),target=(target/scale).tolist(),fov=fov)))
    print(name,len(scene.geometry),flush=True)
