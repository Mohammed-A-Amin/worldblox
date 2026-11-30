"""Blender background script. Usage: blender -b -P scripts/render.py -- build/berkeley"""

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

root = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
meta = json.loads((root / "manifest.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(root / meta["assembly"]))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 5
scene.cycles.use_denoising = True
scene.render.threads_mode = "FIXED"
scene.render.threads = 6
scene.world = bpy.data.worlds.new("Daylight")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.7, 0.8, 0.95, 1)
scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.65
bpy.ops.object.light_add(type="SUN")
sun = bpy.context.object
sun.rotation_euler = (math.radians(30), math.radians(-42), math.radians(-25))
sun.data.energy = 2.4
sun.data.angle = math.radians(8)
bpy.ops.object.camera_add()
camera = bpy.context.object
scene.camera = camera
camera.data.type = "ORTHO"
camera.data.clip_end = 9000
scene.render.resolution_x = 1200
scene.render.resolution_y = 800
scene.render.resolution_percentage = 100


def picture(name, target, offset, scale):
    camera.location = Vector(target) + Vector(offset)
    camera.rotation_euler = (
        (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    camera.data.ortho_scale = scale
    scene.render.filepath = str(root / (name + ".png"))
    bpy.ops.render.render(write_still=True)


picture("overview", (0, 0, 50), (-180, -1120, 1000), 1800)
picture("overhead", (0, 0, 30), (0, -0.01, 1500), 1600)
for target_name, label in (("South Hall", "south-hall"), ("Sather Tower", "campanile")):
    ids = [
        f["id"].replace(":", "_")
        for f in meta["features"]
        if target_name in (f.get("name") or "")
    ]
    objects = [
        o
        for o in scene.objects
        if o.type == "MESH" and any(("_" + fid + "_") in o.name for fid in ids)
    ]
    if objects:
        pts = [o.matrix_world @ Vector(v) for o in objects for v in o.bound_box]
        center = Vector(
            [(min(p[d] for p in pts) + max(p[d] for p in pts)) / 2 for d in range(3)]
        )
        picture(label, center, (90, -65, 60), 160)
