from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path("research/berkeley/accuracy-pilot").resolve()))
from render_realism_glb import render_pose, setup

here=Path(os.environ["WORLDBLOX_BANCROFT_EAST_EXPORT"])
name="Bancroft Steps east"
controls=[json.loads((here/arm/(name+".json")).read_text()) for arm in ("before","after")]
assert controls[0]==controls[1]
for arm in ("before","after"):
    variant=here/arm
    scene,camera=setup(variant/(name+".glb"))
    scene.world.node_tree.nodes.get("Background").inputs[1].default_value=.72
    render_pose(scene,camera,variant/(name+".png"),controls[0],size=(1080,650))
