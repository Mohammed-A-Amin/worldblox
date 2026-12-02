"""Blender background render of one labelled building from each measured Berkeley GLB."""

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--id", action="append", required=True)
p.add_argument("models", nargs="+", type=Path)
a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
a.output.mkdir(parents=True, exist_ok=True)
frame = None
for i, model in enumerate(a.models):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(model))
    sc = bpy.context.scene
    selected = [
        o
        for o in sc.objects
        if o.type == "MESH" and any(("_" + ident + "_") in o.name for ident in a.id)
    ]
    if not selected:
        raise ValueError(a.id)
    for o in sc.objects:
        if o.type == "MESH" and o not in selected:
            o.hide_render = True
    pts = [o.matrix_world @ Vector(c) for o in selected for c in o.bound_box]
    if frame is None:
        lower = Vector([min(p[k] for p in pts) for k in range(3)])
        upper = Vector([max(p[k] for p in pts) for k in range(3)])
        size = (upper - lower).length
        frame = ((lower + upper) / 2, size)
    center, size = frame
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 9
    sc.cycles.use_denoising = True
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 5
    sc.world = bpy.data.worlds.new("Survey preview daylight")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (
        0.73,
        0.77,
        0.81,
        1,
    )
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.7
    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.object
    sun.rotation_euler = (math.radians(33), math.radians(-30), math.radians(-22))
    sun.data.energy = 3
    sun.data.angle = math.radians(12)
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.location = center + Vector((0.8, -1.18, 0.78)) * size
    camera.rotation_euler = (
        (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = size * 1.05
    camera.data.clip_end = 4000
    sc.camera = camera
    sc.render.resolution_x = 760
    sc.render.resolution_y = 520
    sc.render.resolution_percentage = 100
    sc.render.filepath = str(a.output.resolve() / f"view-{i}.png")
    bpy.ops.render.render(write_still=True)
