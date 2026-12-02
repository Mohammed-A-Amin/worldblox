"""Blender background renderer for paired, georeferenced views of complete campus GLBs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

# This script shares the released standalone building preview's lighting.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from render_south_hall import light


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("version", choices=("prior", "updated"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    job = json.loads(args.job.read_text())
    src = job["assemblies"][args.version]
    with Path(src["file"]).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != src["sha256"]:
            raise ValueError("The render input differs from the recorded campus")
    review = json.loads(Path(job["environment_grade"]).read_text())
    if review["assembly_sha256"] != job["assemblies"]["updated"]["sha256"]:
        raise ValueError("Environment review identifies a different updated campus")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(Path(src["file"]).resolve()))
    scene = bpy.context.scene
    light(scene)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = job["samples"]
    scene.cycles.use_denoising = True
    scene.cycles.seed = 1
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = job["panel_size_px"]
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.object.camera_add()
    scene.camera = camera = bpy.context.object
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = 36
    camera.data.clip_start = 0.1
    camera.data.clip_end = 3500

    x0, y0, z0 = job["origin_east_up_south_m"]

    def blender_position(point):
        x, y, z = point
        return Vector((x - x0, z0 - z, y - y0))

    for view in job["views"]:
        eye = blender_position(view["eye_east_up_south_m"])
        look = blender_position(view["look_at_east_up_south_m"])
        camera.location = eye
        camera.rotation_euler = (look - eye).to_track_quat("-Z", "Y").to_euler()
        camera.data.lens = view["lens_mm"]
        scene.render.filepath = str(
            (args.output / (args.version + "-" + view["key"] + ".png")).resolve()
        )
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
