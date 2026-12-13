import json
from pathlib import Path
import sys
root=Path.cwd()
sys.path.insert(0,str(root/"research/berkeley/accuracy-pilot"))
from render_realism_glb import setup, render_pose

folder=Path(sys.argv[sys.argv.index("--")+1])
for path in sorted(folder.glob("*.glb")):
    scene,camera=setup(path)
    scene.cycles.samples=6
    scene.render.threads=2
    render_pose(scene,camera,path.with_suffix(".png"),json.loads(path.with_suffix(".json").read_text()),size=(680,465))
