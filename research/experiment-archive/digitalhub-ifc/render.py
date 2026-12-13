import bpy
import os,numpy as np
from mathutils import Vector
from pathlib import Path
bpy.ops.wm.read_factory_settings(use_empty=True)
path=Path(os.environ['WORLDBLOX_DIGITALHUB_RENDER_DIR']).resolve()
bpy.ops.import_scene.gltf(filepath=str(path/'exterior.glb'))
scene=bpy.context.scene
scene.render.engine='CYCLES';scene.cycles.samples=12;scene.cycles.use_denoising=True
points=[o.matrix_world @ Vector(v) for o in scene.objects if o.type=='MESH' for v in o.bound_box]
low=Vector(tuple(min(p[i] for p in points) for i in range(3)));high=Vector(tuple(max(p[i] for p in points) for i in range(3))); focus=(low+high)/2;focus.z-=.4
bpy.ops.object.camera_add(location=focus+Vector((29,-62,22)));camera=bpy.context.object;scene.camera=camera;camera.rotation_euler=(focus-camera.location).to_track_quat('-Z','Y').to_euler();camera.data.type='ORTHO'; camera.data.ortho_scale=76
bpy.ops.object.light_add(type='SUN',location=(31,-40,80));light=bpy.context.object;light.rotation_euler=(-light.location).to_track_quat('-Z','Y').to_euler();light.data.energy=2.5;light.data.angle=.18
world=bpy.data.worlds.new('Neutral daylight');scene.world=world;world.use_nodes=True;bg=world.node_tree.nodes.get('Background');bg.inputs[0].default_value=(.62,.69,.78,1);bg.inputs[1].default_value=.7
scene.render.resolution_x=850;scene.render.resolution_y=430;scene.render.resolution_percentage=100;scene.render.filepath=str(path/'exterior.png');bpy.ops.render.render(write_still=True)
