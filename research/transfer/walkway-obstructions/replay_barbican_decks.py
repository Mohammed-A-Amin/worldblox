"""Fetch the cataloged London rasters and run the stock Worldblox CLI on this transfer grid."""
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import subprocess
import sys

from worldblox.grid import Grid

BOUNDS = (-.0968,51.5182,-.0911,51.5218)


def main(output):
    fetch = run_path(str(Path(__file__).resolve().parents[1]/'terrain-resolution/dem.py'))['snapshot']
    grid = Grid(BOUNDS)
    folders=[]
    for provider in ('england','england-surface'):
        _,source=fetch(grid,provider)
        key=sha256(json.dumps(source['bounds']).encode()).hexdigest()[:16]
        folders.append(str(Path('.cache/tnm-dem')/(provider+'-'+key)))
    subprocess.run([sys.executable,'-m','worldblox.build','--bounds',*map(str,BOUNDS),
                    '--survey-rasters',*folders,'--fit-walking-decks','--output',str(output)],check=True)


if __name__=='__main__':main(Path(sys.argv[1]))
