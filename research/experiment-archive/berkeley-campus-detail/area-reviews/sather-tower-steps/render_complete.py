"""Render the fully supported stair using the earlier fixed camera and lighting."""
import json
from pathlib import Path
import os
import sys

sys.path.insert(0,str(Path("research/berkeley/accuracy-pilot").resolve()))
from render_realism_glb import render_pose,setup

root=Path(os.environ["WORLDBLOX_SATHER_STEPS_EXPORT"])
name="Sather Tower stairs"
staged=root/"after-support"
pose=json.loads((staged/(name+".json")).read_text())
assert pose==json.loads((root/"before"/(name+".json")).read_text())
scene,camera=setup(staged/(name+".glb"))
scene.world.node_tree.nodes.get("Background").inputs[1].default_value=.72
render_pose(scene,camera,staged/(name+".png"),pose,size=(1080,650))
