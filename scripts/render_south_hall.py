"""Blender: render a held-out camera and exterior views from the standalone South Hall GLB."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def ground_plane(height, center, extent):
    bpy.ops.mesh.primitive_plane_add(
        size=extent * 20, location=(center.x, center.y, height)
    )
    material = bpy.data.materials.new("Display ground")
    material.diffuse_color = (0.23, 0.24, 0.22, 1)
    bpy.context.object.data.materials.append(material)


def light(scene):
    scene.world = bpy.data.worlds.new("Daylight")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes.get("Background")
    sky.inputs[0].default_value = (0.66, 0.77, 0.94, 1)
    sky.inputs[1].default_value = 0.75
    bpy.ops.object.light_add(type="SUN")
    sunlight = bpy.context.object
    sunlight.rotation_euler = (
        Vector((-0.65, 0.8, -0.93)).to_track_quat("-Z", "Y").to_euler()
    )
    sunlight.data.energy = 3.0
    sunlight.data.angle = math.radians(8)


def save(scene, output, name, size):
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.filepath = str((output / (name + ".png")).resolve())
    bpy.ops.render.render(write_still=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("grade", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only-camera", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    args.output.mkdir(parents=True, exist_ok=True)
    grade = json.loads(args.grade.read_text())
    if hashlib.sha256(args.model.read_bytes()).hexdigest() != grade["model_sha256"]:
        raise ValueError("Camera grade belongs to another model file")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.model.resolve()))
    scene = bpy.context.scene
    corners = [
        o.matrix_world @ Vector(p)
        for o in scene.objects
        if o.type == "MESH"
        for p in o.bound_box
    ]
    minimum = Vector(map(min, zip(*corners)))
    maximum = Vector(map(max, zip(*corners)))
    center, span = (minimum + maximum) / 2, maximum - minimum
    extent = max(span.x, span.y)
    grade_z = grade["entrance_grade_local_m"]
    ground_plane(grade_z - 0.05, center, extent)
    light(scene)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    scene.camera = camera
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = 36
    camera.data.clip_start = 0.1
    camera.data.clip_end = max(350, extent * 8)

    # glTF uses Y-up / Z-south. Blender uses Z-up / Y-north. Optical coordinates
    # look along +Z with Y down. Blender cameras look along -Z with Y up.
    gltf_to_blender = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    optical_to_camera = Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))
    camera.matrix_world = (
        gltf_to_blender @ Matrix(grade["cv_camera_to_gltf_model_m"]) @ optical_to_camera
    )
    size = grade["image_size_px"]
    camera.data.lens = grade["intrinsics_px"][0][0] * camera.data.sensor_width / size[0]
    save(scene, args.output, "photo-camera", size)
    if args.only_camera:
        return

    ax, az = grade["entrance_wall_axis_east_south"]
    station = Vector((ax, -az, 0))
    outward = Vector((-az, -ax, 0))
    ox, oy, oz = grade["entrance_wall_origin_local_m"]
    entrance = Vector((ox, -oz, oy))
    for name, distance, lateral, lens, height in (
        ("front-walkup", 52, -7, 33, 9.7),
        ("front-entrance", 24, -9, 28, 6.0),
    ):
        camera.location = entrance + distance * outward + lateral * station
        camera.location.z = grade_z + 1.65
        target = entrance + Vector((0, 0, height))
        camera.rotation_euler = (
            (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        )
        camera.data.lens = lens
        save(scene, args.output, name, (1050, 700))

    for name, direction, eye_height in (
        ("east", (1, -0.34), 0.24),
        ("north", (0.32, 1), 0.28),
        ("west", (-1, 0.38), 0.24),
        ("south", (-0.28, -1), 0.28),
        ("roof-and-front", (1, -0.92), 1.35),
    ):
        ray = Vector((*direction, 0)).normalized()
        camera.location = center + ray * extent * 1.54
        camera.location.z = minimum.z + span.z * eye_height
        target = Vector((center.x, center.y, minimum.z + span.z * 0.49))
        camera.rotation_euler = (
            (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        )
        camera.data.lens = 44
        save(scene, args.output, name, (960, 680))


if __name__ == "__main__":
    main()
