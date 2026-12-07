"""Render the refined exported meshes with matched cameras in Blender."""

import argparse
import json
import math
from pathlib import Path

import bpy
from mathutils import Vector


def blender_axes(position):
    x,y,z=position
    return Vector((x,-z,y))


def setup(asset):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(asset.resolve()))
    scene=bpy.context.scene
    scene.render.engine="CYCLES"
    scene.cycles.samples=12
    scene.cycles.use_denoising=True
    scene.cycles.max_bounces=3
    scene.render.threads_mode="FIXED"
    scene.render.threads=5
    scene.render.resolution_x=1000
    scene.render.resolution_y=870
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format="PNG"
    scene.view_settings.view_transform="AgX"
    bpy.context.preferences.edit.use_global_undo=False

    world=bpy.data.worlds.new("Matched daylight")
    scene.world=world
    world.use_nodes=True
    bg=world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value=(.44,.62,.86,1)
    bg.inputs[1].default_value=.48
    lamp=bpy.data.lights.new("Sun",type="SUN")
    lamp.energy=2.1
    lamp.angle=.13
    sun=bpy.data.objects.new("Sun",lamp)
    scene.collection.objects.link(sun)
    sun.rotation_euler=Vector((.42,.58,-1)).to_track_quat("-Z","Y").to_euler()

    lens=bpy.data.cameras.new("Frozen camera")
    lens.sensor_fit="VERTICAL"
    lens.angle_y=math.radians(55)
    lens.clip_end=2600
    camera=bpy.data.objects.new("Frozen camera",lens)
    scene.collection.objects.link(camera)
    scene.camera=camera
    return scene,camera


def render_pose(scene,camera,out,pose,*,size=(1000,870)):
    scene.render.resolution_x,scene.render.resolution_y=size
    camera.data.angle_y=math.radians(pose.get("fov",55))
    camera.location=blender_axes(pose["eye"])*.28
    look=blender_axes(pose["target"])*.28-camera.location
    camera.rotation_euler=look.to_track_quat("-Z","Y").to_euler()
    out.parent.mkdir(parents=True,exist_ok=True)
    scene.render.filepath=str(out.resolve())
    bpy.ops.render.render(write_still=True)


def render(asset,out,pose):
    scene,camera=setup(asset)
    render_pose(scene,camera,out,pose)


def render_campus(region,arms,selected):
    views=json.loads((region/"cameras.json").read_text())
    plan={"Campus":"Overview","Sproul Plaza":"Roof and eaves","Hearst and Giannini":"Across sidewalk",
          "Telegraph and Bancroft":"Across sidewalk","Giannini steps":"Stair detail", "Reported view":"Reported roof view"}
    for arm in arms:
        scene,camera=setup(region/arm/"Measured scene.glb")
        scene.world.node_tree.nodes.get("Background").inputs[1].default_value=.72
        for name,shot in plan.items():
            if selected and name not in selected:
                continue
            pose=next((p for p in views.get(name, ()) if p["id"]==shot), None)
            if pose is None:
                continue
            size=(1490,900) if name=="Campus" else (1140,850)
            render_pose(scene,camera,region/"Renders"/name/f"{arm}.png",pose,size=size)


def run(region,arms,shot):
    controls=json.loads((region/"controls.json").read_text())
    pose=next(x for x in controls["views"] if x["id"]==shot)
    for arm in arms:
        asset=region/arm/"Measured scene.glb"
        render(asset,region/"GLB renders"/f"{arm} - {shot}.png",pose)


def render_refinement(region,arms,selected):
    views=json.loads((region/"Refinement cameras.json").read_text())
    for name,pose in views.items():
        if selected and name not in selected:
            continue
        for arm in arms:
            source=region/"Review excerpts"/f"{name} - {arm}.glb"
            scene,camera=setup(source)
            scene.world.node_tree.nodes.get("Background").inputs[1].default_value=.72
            render_pose(scene,camera,region/"Renders"/name/f"{arm}.png",pose,size=(1120,820))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site",type=Path)
    parser.add_argument("--arms",nargs="+")
    parser.add_argument("--shot",default="Across sidewalk")
    parser.add_argument("--campus",action="store_true")
    parser.add_argument("--refinement",action="store_true")
    parser.add_argument("--area",action="append")
    args=parser.parse_args()
    if args.refinement:
        render_refinement(args.site,args.arms or ["Before","After"],args.area)
    elif args.campus:
        render_campus(args.site,args.arms or ["Baseline","Rebuilt"],args.area)
    else:
        run(args.site,args.arms or ["Baseline","Both"],args.shot)
