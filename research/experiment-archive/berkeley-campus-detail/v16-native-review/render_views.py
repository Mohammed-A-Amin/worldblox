import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path("research/berkeley/accuracy-pilot").resolve()))
from render_realism_glb import render_pose, setup

base = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
for name, pose in json.loads((base/"poses.json").read_text()).items():
    scene, camera = setup(base/(name + ".glb"))
    scene.world.node_tree.nodes.get("Background").inputs[1].default_value = .72
    scene.cycles.samples = 10
    render_pose(scene, camera, base/(name + ".png"), pose, size=(1350, 800))
