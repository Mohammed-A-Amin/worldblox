"""Render the same close eye-level and elevated cameras for both grove variants."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / "research/berkeley/accuracy-pilot"))
from render_realism_glb import render_pose, setup


out = Path(__file__).resolve().parent
manifest = json.loads((out.parent.parent / "refined/Rebuilt/geometry/manifest.json").read_text())
origin = manifest["assembled_origin_east_up_south_m"]
grade = json.loads((out / "canopy-grade.json").read_text())
ground = sorted(tree["bounds"][0][1] for tree in grade["trees"])[len(grade["trees"])//2]

def position(east, up, south):
    return [(value-zero)/.28 for value,zero in zip([east,up,south],origin,strict=True)]


poses = {
    "walk": dict(eye=position(797, ground+2.0, 296), target=position(798, ground+3.6, 325), fov=44),
    "oblique": dict(eye=position(779, ground+16, 311), target=position(800, ground+4, 326), fov=36),
}
for arm in ("before", "after"):
    scene, camera = setup(out / f"esplanade-context-{arm}.glb")
    scene.cycles.samples = 8
    for name, pose in poses.items():
        render_pose(scene, camera, out / f"{name}-{arm}.png", pose, size=(940,620))
