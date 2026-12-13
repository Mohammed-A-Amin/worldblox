"""Render frozen host and candidate with one offline camera in Blender."""
import json
from pathlib import Path
import bpy
from mathutils import Vector

here=Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
bpy.ops.import_scene.gltf(filepath=str(here/"mccone-context.glb"))
bpy.ops.import_scene.gltf(filepath=str(here/"mccone-south-canopy.glb"))
r=json.loads((here/"review.json").read_text())
f=r["frame"]
origin=r["assembly_origin_east_up_south_m"]


def point(s,d,h):
    x,z=[a+s*b+d*c for a,b,c in zip(f["station_zero_east_south_m"],f["axis_east_south"],f["outward_east_south"])]
    return Vector((x-origin[0],origin[2]-z,h-origin[1]))


camera=bpy.data.objects.new("South entry camera",bpy.data.cameras.new("South entry camera"))
scene.collection.objects.link(camera)
scene.camera=camera
camera.location=point(11,17,95.1)
camera.rotation_euler=(point(15.6,0,97.45)-camera.location).to_track_quat("-Z","Y").to_euler()
camera.data.lens=35
scene.render.engine="BLENDER_WORKBENCH"
scene.display.shading.color_type="VERTEX"
scene.display.shading.light="STUDIO"
scene.display.shading.show_cavity=True
scene.display.shading.show_shadows=True
scene.view_settings.view_transform="Standard"
scene.render.resolution_x=1040
scene.render.resolution_y=660
scene.render.resolution_percentage=100
candidate=[ob for ob in scene.objects if "_south_canopy_" in ob.name]
assert len(candidate)==2
for tag,hide in [("before",True),("after",False)]:
    for ob in candidate:
        ob.hide_render=hide
    scene.render.filepath=str(here/f"clay-{tag}.png")
    bpy.ops.render.render(write_still=True)
