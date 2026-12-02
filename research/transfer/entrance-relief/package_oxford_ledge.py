"""Export the surveyed surface projecting toward the Oxford parking area."""
import json
from pathlib import Path
import sys
import numpy as np
import shapely
from package_pulse_surface import package_plane
from worldblox.grid import Grid
from worldblox.terrain import TerrainFaces


def build(base,out):
    evidence=Path('build/oxford-wall-evidence')
    data=json.loads(Path('research/transfer/entrance-relief/oxford-ledge.json').read_bytes())
    poly=shapely.from_wkb((evidence/'outline.wkb').read_bytes())
    package_plane(base,out,dict(origin=data['center'],plane=data['plane']),poly,'w109187426',
                  'oxford_wall_projection','surveyed_wall_projection',.09,[.55,.54,.50,1])
    origin=np.array(json.loads((out/'manifest.json').read_bytes())['assembled_origin_east_up_south_m'])
    ground=TerrainFaces(next(Grid().tiles()).polygon.bounds,np.load(out/'terrain/r00_c00.npy'))
    cameras=[]
    for xy,target in [([25,47],[18,71.8,38]),([8,47],[17,71.8,38])]:
        h=ground.height(np.array([xy]))[0]
        cameras.append(dict(name='Oxford paved approach',eye=(np.array([xy[0],h+1.65,xy[1]])-origin).tolist(),
                            target=(target-origin).tolist()))
    (out/'cameras.json').write_text(json.dumps(cameras))


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
