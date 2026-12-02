"""Blender: -b -P scripts/render_street_detail.py -- BUILD OBSERVATIONS OUTPUT.png [--camera-from BASELINE.json]."""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def horizontal(manifest, lonlat):
    """Project WGS84 to Blender east/north meters about the assembled model origin."""
    west, south, east, north = manifest["bounds_wsen"]
    ox, _, oz = manifest["assembled_origin_east_up_south_m"]
    x = ((lonlat[0] - west) % 360) / ((east - west) % 360) * manifest["width_m"]
    z = (north - lonlat[1]) / (north - south) * manifest["height_m"]
    return Vector((x - ox, oz - z, 0.0))


def ground_height(scene, point):
    for obj in scene.objects:
        if obj.type != "MESH" or not obj.name.endswith("_ground"):
            continue
        matrix = obj.matrix_world
        inverse = matrix.inverted()
        start = inverse @ (point + Vector((0, 0, 10000)))
        down = inverse.to_3x3() @ Vector((0, 0, -1))
        hit, position, _, _ = obj.ray_cast(start, down)
        if hit:
            return (matrix @ position).z
    raise ValueError(f"Camera or facade misses the exported terrain at {point.xy}")


def camera_settings(scene, manifest, observations):
    origin = horizontal(manifest, observations["axis_origin_lonlat"])
    positive = horizontal(manifest, observations["axis_positive_lonlat"])
    axis = (positive - origin).normalized()
    # glTF +Z points south, whereas Blender +Y points north.
    normal = Vector((axis.y, -axis.x, 0.0))
    left, right = observations["observed_wall_stations_m"]
    span = right - left
    feature = next(f for f in manifest["features"] if f["id"] == observations["feature_id"])
    station = (left + right) / 2
    for piece in feature["pieces"]:
        crown = piece.get("portico", {}).get("points_m", {}).get("arch_crown")
        if crown:
            station = crown[0]
            break
    center = origin + axis * station
    eye = center + normal * (span * 0.8) - axis * (span * 0.44)
    eye.z = ground_height(scene, eye) + 1.65
    target = center.copy()
    target.z = ground_height(scene, center) + span * 0.22
    sun = (normal * 0.7 - axis * 1.25 + Vector((0, 0, 1))).normalized()
    return {
        "camera_m": list(eye),
        "target_m": list(target),
        "sun_direction_from_subject": list(sun),
        "focal_length_mm": 27,
        "bounds_wsen": manifest["bounds_wsen"],
        "origin_east_up_south_m": manifest["assembled_origin_east_up_south_m"],
        "feature_id": observations["feature_id"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--camera-from", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    manifest = json.loads((args.build / "manifest.json").read_text())
    observations = json.loads(args.observations.read_text())
    fid = observations["feature_id"]
    if fid not in {f["id"] for f in manifest["features"]}:
        raise ValueError(f"{fid} missing from build")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str((args.build / manifest["assembly"]).resolve()))
    scene = bpy.context.scene
    marker = f"_{fid.replace(':', '_')}_"
    objects = [o for o in scene.objects if o.type == "MESH"]
    if not any(marker in o.name for o in objects):
        raise ValueError(f"No imported mesh for {fid}")
    for obj in objects:
        obj.hide_render = marker not in obj.name and not obj.name.endswith("_ground")

    settings = (
        json.loads(args.camera_from.read_text())
        if args.camera_from
        else camera_settings(scene, manifest, observations)
    )
    if (
        settings["bounds_wsen"] != manifest["bounds_wsen"]
        or settings["origin_east_up_south_m"]
        != manifest["assembled_origin_east_up_south_m"]
        or settings["feature_id"] != fid
    ):
        raise ValueError("Comparison camera uses a different coordinate frame or building")

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.world = bpy.data.worlds.new("Diffuse sky")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes.get("Background")
    sky.inputs[0].default_value = (0.70, 0.78, 0.88, 1)
    sky.inputs[1].default_value = 0.45
    material = bpy.data.materials.new("Neutral geometry")
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (0.52, 0.52, 0.52, 1)
    shader.inputs["Roughness"].default_value = 0.85
    bpy.context.view_layer.material_override = material

    bpy.ops.object.light_add(type="SUN")
    lamp = bpy.context.object
    direction = -Vector(settings["sun_direction_from_subject"])
    lamp.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    lamp.data.energy = 3.5
    lamp.data.angle = math.radians(3)
    bpy.ops.object.camera_add(location=settings["camera_m"])
    camera = bpy.context.object
    look = Vector(settings["target_m"]) - camera.location
    camera.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = settings["focal_length_mm"]
    camera.data.clip_end = 3500
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = 1000, 700
    scene.render.resolution_percentage = 100
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(args.output.resolve())
    bpy.ops.render.render(write_still=True)
    args.output.with_suffix(".json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
