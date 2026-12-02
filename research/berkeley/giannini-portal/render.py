"""Blender clay rendering of the actual reopened Studio GLB, without the source photos."""

import json
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path.cwd()
HERE = ROOT / "research/berkeley/giannini-portal"
OUT = ROOT / "build/giannini-portal"
reg = json.loads((HERE.parent / "giannini-views/construction.json").read_bytes())
geo = json.loads((HERE.parent / "giannini-views/toe-fit.json").read_bytes())
c = json.loads((HERE / "construction.json").read_bytes())


def axes(vector, matrix):
    return Vector([sum(vector[i] * matrix[i][j] for i in range(3)) for j in range(3)])


def blender_vec(q):
    a = axes(axes(q, reg["world_axes"]), geo["world_refit_rotation"])
    return Vector((a.x, -a.z, a.y)).normalized()


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(OUT / "giannini-portal-studio.glb"))
world = bpy.data.worlds.new("Neutral studio")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (
    0.63,
    0.68,
    0.72,
    1,
)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45
scene = bpy.context.scene
scene.world = world
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 20
scene.cycles.use_denoising = True
scene.render.resolution_percentage = 100
scene.render.resolution_x = 1100
scene.render.resolution_y = 720
scene.view_settings.view_transform = "AgX"
objs = [o for o in scene.objects if o.type == "MESH"]
right, up, front = [blender_vec(v) for v in c["front_axes_local"]]
verts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
width = max(v @ right for v in verts) - min(v @ right for v in verts)
target = sum(
    (
        axis * (max(v @ axis for v in verts) + min(v @ axis for v in verts)) / 2
        for axis in [right, up, front]
    ),
    Vector((0, 0, 0)),
)
for obj in objs:
    name = obj.name
    if "observed-frame-lines" in name:
        grey = 0.22
    elif name.endswith("back"):
        grey = 0.10
    else:
        grey = 0.65
    mat = bpy.data.materials.new("neutral clay " + name)
    mat.diffuse_color = (grey, grey, grey, 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (grey, grey, grey, 1)
    bsdf.inputs["Roughness"].default_value = 0.9
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def light(name, dir, power, size):
    src = bpy.data.lights.new(name, "AREA")
    src.energy = power
    src.shape = "DISK"
    src.size = size
    o = bpy.data.objects.new(name, src)
    scene.collection.objects.link(o)
    o.location = target + dir
    o.rotation_euler = (target - o.location).to_track_quat("-Z", "Y").to_euler()


light("soft side lighting", front * 9 - right * 8 + up * 11, 2700, 5)
light("broad fill", front * 10 + right * 7 + up * 3, 950, 7)
cam = bpy.data.cameras.new("camera")
camera = bpy.data.objects.new("camera", cam)
scene.collection.objects.link(camera)
scene.camera = camera
cam.lens = 42
for name, dir in [
    ("front", front * 1.42 + right * 0.17 - up * 0.1),
    ("oblique", front * 1.32 - right * 0.66 - up * 0.11),
]:
    camera.location = target + width * dir
    camera.rotation_euler = (
        (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    scene.render.filepath = str(OUT / f"portal-clay-{name}.png")
    bpy.ops.render.render(write_still=True)
