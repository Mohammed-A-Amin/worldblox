"""Render the assembled-meter candidate with two local viewpoints in Blender."""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix,Vector

here = Path(sys.argv[-1])
review = json.loads((here/"review.json").read_text())
frame = Matrix(review["placement"]["wall_to_native_assembled_m"])
basis = Matrix(((1,0,0,0),(0,0,-1,0),(0,1,0,0),(0,0,0,1)))
wall = basis @ frame
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(here/review["assembled_meters_glb"]))
scene = bpy.context.scene
scene.world = bpy.data.worlds.new("Ambient")
scene.world.color = (.23,.23,.23)
scene.render.engine = "CYCLES"
scene.cycles.samples = 16
scene.cycles.use_denoising = True
scene.render.resolution_x = 660
scene.render.resolution_y = 730
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = "AgX"
bpy.ops.object.light_add(type="AREA",location=wall@Vector((28,110,9)))
key=bpy.context.object
key.rotation_euler=((wall@Vector((34,96,-1)))-key.location).to_track_quat("-Z","Y").to_euler()
key.data.energy = 2500
key.data.shape = "DISK"
key.data.size = 8
bpy.ops.object.camera_add()
cam = bpy.context.object
cam.data.lens = 39
scene.camera = cam
for label,eye,target in [
    ("front",(34.55,96.05,15.5),(34.55,96.05,-1.5)),
    ("oblique",(42.8,94.3,10),(34.55,96.2,-1.49)),
]:
    cam.location = wall@Vector(eye)
    direction = (wall@Vector(target))-cam.location
    cam.rotation_euler = direction.to_track_quat("-Z","Y").to_euler()
    scene.render.filepath = str(here/("entrance-"+label+".png"))
    bpy.ops.render.render(write_still=True)
