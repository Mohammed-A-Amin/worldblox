import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
sys.path.insert(0,str(Path.cwd()/"research/berkeley/accuracy-pilot"))
from render_realism_glb import setup, render_pose

folder=Path(sys.argv[sys.argv.index("--")+1])
for path in sorted(folder.glob("*.glb")):
    scene,camera=setup(path)
    scene.cycles.samples=12
    scene.render.threads=3
    scene.world.node_tree.nodes.get("Background").inputs[1].default_value=.70
    bpy.data.objects["Sun"].rotation_euler=Vector((-.57,.24,-1)).to_track_quat("-Z","Y").to_euler()
    bpy.data.objects["Sun"].data.energy=2.2
    render_pose(scene,camera,path.with_suffix(".png"),json.loads(path.with_suffix(".json").read_text()),size=(1050,665))
