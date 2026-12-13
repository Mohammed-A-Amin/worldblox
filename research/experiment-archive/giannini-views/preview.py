from pathlib import Path
import bpy
from mathutils import Vector
p=Path('build/giannini-views').resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(p/'giannini-entrance-studio.glb'))
meshes=[x for x in bpy.context.scene.objects if x.type=='MESH']
points=[x.matrix_world@Vector(c) for x in meshes for c in x.bound_box];low=Vector([min(v[i] for v in points) for i in range(3)]);high=Vector([max(v[i] for v in points) for i in range(3)])
center=(high+low)/2
scene=bpy.context.scene
bpy.ops.object.camera_add(location=center+Vector((22,-9,4)))
camera=bpy.context.object;camera.rotation_euler=(center-camera.location).to_track_quat('-Z','Y').to_euler();camera.data.type='ORTHO';camera.data.ortho_scale=28
scene.camera=camera;scene.render.engine='BLENDER_WORKBENCH';sh=scene.display.shading;sh.light='STUDIO';sh.color_type='SINGLE';sh.single_color=(.72,.72,.69);sh.show_shadows=True;sh.show_cavity=True;sh.cavity_type='WORLD';sh.background_type='WORLD';scene.world=bpy.data.worlds.new('Background');scene.world.color=(.035,.045,.06)
scene.render.resolution_x=960;scene.render.resolution_y=520;scene.render.resolution_percentage=100;scene.render.filepath=str(p/'geometry-preview.png');bpy.ops.render.render(write_still=True)
