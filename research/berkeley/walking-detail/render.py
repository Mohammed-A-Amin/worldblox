"""Render matching street views of both local GLBs with the same light and lens."""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

base, after = map(Path, sys.argv[sys.argv.index("--") + 1 :])
views = json.loads((after / "cameras.json").read_text())


def blender_xyz(v):
    return Vector((v[0], -v[2], v[1]))


for label, folder in [("before", base), ("after", after)]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str((folder / "campus.glb").resolve()))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 4
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 800, 520
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Overcast daylight")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (
        0.75,
        0.84,
        1,
        1,
    )
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.85
    bpy.ops.object.light_add(type="SUN")
    bpy.context.object.rotation_euler = (0.66, -0.51, -0.3)
    bpy.context.object.data.energy = 3
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    cam.data.lens = 24
    cam.data.clip_end = 4500
    scene.camera = cam
    for i, v in enumerate(views):
        cam.location = blender_xyz(v.get(f"eye_{label}", v["eye"]))
        cam.rotation_euler = (
            (blender_xyz(v.get(f"target_{label}", v["target"])) - cam.location)
            .to_track_quat("-Z", "Y")
            .to_euler()
        )
        scene.render.filepath = str((after / f"{i}-{label}.png").resolve())
        bpy.ops.render.render(write_still=True)
