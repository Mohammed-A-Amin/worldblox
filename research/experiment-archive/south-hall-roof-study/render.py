from pathlib import Path
import bpy
from mathutils import Vector
root=Path.cwd()/'build/south-hall-roof-study'
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(root/'south-hall-roof.glb'))
sc=bpy.context.scene
sc.render.engine='CYCLES';sc.cycles.samples=10
sc.cycles.use_denoising=True;sc.render.threads_mode='FIXED';sc.render.threads=4
sc.world=bpy.data.worlds.new('Ambient daylight');sc.world.use_nodes=True;sc.world.node_tree.nodes['Background'].inputs[0].default_value=(.48,.57,.72,1);sc.world.node_tree.nodes['Background'].inputs[1].default_value=.65
bpy.ops.object.light_add(type='SUN');obj=bpy.context.object;obj.rotation_euler=Vector((-.65,-.4,-.8)).to_track_quat('-Z','Y').to_euler();obj.data.energy=2.6;obj.data.angle=.10
bpy.ops.object.camera_add();cam=bpy.context.object;sc.camera=cam;focus=Vector((0,0,16.3));cam.location=focus+Vector((62,-38,34));cam.rotation_euler=(focus-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.type='ORTHO';cam.data.ortho_scale=53
sc.render.resolution_x=850;sc.render.resolution_y=470;sc.render.resolution_percentage=100;sc.render.filepath=str(root/'roof-detail.png');bpy.ops.render.render(write_still=True)
