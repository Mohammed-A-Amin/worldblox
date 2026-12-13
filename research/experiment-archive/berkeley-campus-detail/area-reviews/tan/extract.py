from pathlib import Path
import json
import numpy as np
from points import extract
from worldblox.grid import Grid

out=Path(__file__).parent
geom=out.parents[1]/'ground-photo-campus-v16-verified/Rebuilt/geometry'
manifest=json.loads((geom/'manifest.json').read_bytes())
sources=json.loads((geom/'sources.json').read_bytes())
edge_id='w24024503-e0002'
edge=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features'][edge_id]
start,axis,normal=(np.asarray(edge[k]) for k in ('start','axis','outward'))
sections={}
for offset in (0,6,12):
    recenter=start-4*axis-offset*normal
    points=np.array([recenter+x*axis+d*normal for x in [0,31] for d in [-3,3]])
    sections[str(offset)]={**edge,'start':recenter.tolist(),'length_m':31,'bounds':[*points.min(axis=0),*points.max(axis=0)]}
grid=Grid(manifest['bounds_wsen'],manifest['tile_size_m'])
extract('berkeley',Path('.cache'),out/'survey',selection=(grid,sections,{'station_shift_m':4},sources))
for label in ['primary_lidar','evaluation_only_lidar']:
    name=out/'survey'/f'{label}.npz'
    with np.load(name) as archive:
        scans=[]
        for offset in sections:
            vals=archive[offset]
            vals[:,0]-=4
            vals[:,1]-=float(offset)
            scans.append(vals)
    np.save(name.with_suffix('.npy'),np.concatenate(scans))
