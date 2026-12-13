from pathlib import Path
import json
import numpy as np
from points import extract
from worldblox.grid import Grid

folder=Path(__file__).parent
geom=folder.parents[1]/'ground-photo-campus-v14-verified/Rebuilt/geometry'
manifest=json.loads((geom/'manifest.json').read_bytes())
source=json.loads((geom/'sources.json').read_bytes())
eid='w25887540-e0001'
edge=json.loads(Path('build/wall-observability/edges.json').read_bytes())['features'][eid]
start, axis, outward = (np.asarray(edge[k]) for k in ('start','axis','outward'))
crops={}
for band in (0,5.9,11.8):
    recenter=start-7*axis-band*outward
    horizontal=np.array([recenter+distance*axis+offset*outward for distance in [0,42] for offset in [-3,3]])
    key=f'offset-{band}'
    crops[key]={**edge,'start':recenter.tolist(),'length_m':42,
                'bounds':[*horizontal.min(axis=0),*horizontal.max(axis=0)]}
grid=Grid(manifest['bounds_wsen'],manifest['tile_size_m'])
extract('berkeley',Path('.cache'),folder/'survey',selection=(grid,crops,{'station_origin_shift_m':7},source))
for label in ['primary_lidar','evaluation_only_lidar']:
    name=folder/'survey'/f'{label}.npz'
    with np.load(name) as values:
        a=[]
        for key in crops:
            points=values[key]
            points[:,0]-=7
            points[:,1]=float(key.split('-')[-1])-points[:,1]
            a.append(points)
    points=np.concatenate(a)
    np.save(name.with_suffix('.npy'),points)
