"""Replay a campus build with the existing low-relief scenery option enabled."""
import json
from pathlib import Path
import sys
from worldblox.build import compile_region
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.policy import read_program
from worldblox.survey import prepare_survey

base,output=map(Path,sys.argv[1:])
if output.exists():
    raise FileExistsError(output)
m=json.loads((base/'manifest.json').read_bytes())
grid=Grid(m['bounds_wsen'])
survey=prepare_survey(grid,Path('.cache/worldblox'))
features,scenery,source=load_map(grid,Path('.cache/osm'),building_passages=False)
scenery.low_relief_paving=True
compile_region(grid,survey,features,scenery,source,output,read_program(m['policy']),registered_facades=True)
(output/'cameras.json').write_bytes((base/'cameras.json').read_bytes())
