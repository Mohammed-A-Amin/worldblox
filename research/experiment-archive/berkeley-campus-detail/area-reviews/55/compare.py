"""Render both leaf shapes from the same three fixed proof cameras."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / "research/berkeley/accuracy-pilot"))
from render_realism_glb import render_pose, setup


ROOT = Path(__file__).resolve().parent
ORIGIN = (783.0683062573597, 57., 405.1282866519269)


def pose(eye, target, fov):
    local = lambda position: [(point-axis)/.28 for point,axis in zip(position,ORIGIN,strict=True)]
    return {"eye":local(eye), "target":local(target), "fov":fov}


views = {
    "near": pose((788,102,301.5),(794,103,309.0),38),
    "pedestrian": pose((795.5,99.9,300.5),(797,103.3,310.0),49),
    "diagonal": pose((790,106.8,303),(796.5,102.8,310.0),45),
}

arms = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else ("lobes", "leaves", "leaves-and-cores", "sprigs")
for arm in arms:
    scene, camera = setup(ROOT/f"{arm}.glb")
    scene.cycles.samples = 9
    for view, data in views.items():
        render_pose(scene, camera, ROOT/f"{view}-{arm}.png", data, size=(980,730))
