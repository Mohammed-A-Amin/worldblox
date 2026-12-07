"""Render both Sproul Plaza exports with the same Blender camera and light."""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def render(root, label):
    model = root / label
    manifest = json.loads((model / "manifest.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str((model / manifest["assembly"]).resolve()))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 880
    scene.render.resolution_y = 680
    scene.render.image_settings.file_format = "PNG"

    scene.world = bpy.data.worlds.new("Daylight")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs[0].default_value = (0.78, 0.86, 1, 1)
    background.inputs[1].default_value = 0.65
    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.object
    sun.rotation_euler = Vector((0.55, 0.25, -1)).to_track_quat("-Z", "Y").to_euler()
    sun.data.energy = 2
    sun.data.angle = 0.13

    bpy.ops.object.camera_add(location=(80, -128, 164))
    camera = bpy.context.object
    scene.camera = camera
    camera.rotation_euler = (
        Vector((0, 0, 5)) - camera.location
    ).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 200
    scene.render.filepath = str((root / f"{label}-oblique.png").resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    root = Path(sys.argv[-1])
    for label in ("before", "after"):
        render(root, label)
