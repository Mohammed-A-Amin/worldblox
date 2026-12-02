"""Hold out complete acquisition strips at the sloped Wheeler doorway."""
import json
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Point
from doorway_returns import HERE, extract, measurements
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

base=Path('build/berkeley-low-paving-cli')
m=json.loads((base/'manifest.json').read_bytes())
scene=trimesh.load_scene(base/'campus.glb',process=False)
origin=np.array(m['assembled_origin_east_up_south_m'])
grid=Grid(m['bounds_wsen']);_,scenery,_=load_map(grid,Path('.cache/osm'))
door=next(d for group in scenery.entrances.values() for d in group if d.node==12632518271)
grade=next(r['threshold'] for r in json.loads((HERE/'low-paving-cli-contacts.json').read_bytes())['rows'] if r['node']==door.node)
points=extract(grid,Point(door.origin).buffer(3),'CA_AlamedaCo_3_2021',classes=(0,1,2,6),point_source_ids=True)
delta=points[:,:2]-door.origin;x=delta@door.axis;z=delta@door.normal
idx=(points[:,3]==points[:,4])&(abs(points[:,2]-grade)<.65)&(abs(x)<=door.width/2+.25)&(z>=.05)&(z<=1.55)
points=points[idx];x=x[idx];z=z[idx]
actual=np.full(len(x),np.nan)
for n in scene.graph.nodes_geometry:
    if '_brick_' not in n:continue
    t,k=scene.graph[n];off=origin+t[:3,3];mesh=scene.geometry[k]
    actual=np.fmax(actual,mesh_heights(mesh,points[:,:2]-off[[0,2]])+off[1])
trials=[]
splits=[points[:,5].astype(int)%2==p for p in (0,1)]
splits.extend(points[:,5]!=strip for strip in np.unique(points[:,5]))
for train in splits:
    fit=measurements(door,points,np.flatnonzero(train))
    row=dict(train=np.unique(points[train,5]).tolist(),fit=fit)
    if 'sill_m' in fit:
        ids=(~train)&np.isfinite(actual);pred=fit['sill_m']+x*fit['side_slope']+(z-.08)*fit['out_slope']
        row.update(held=int(ids.sum()),mesh_mae_m=float(abs(actual[ids]-points[ids,2]).mean()),
                   fit_mae_m=float(abs(pred[ids]-points[ids,2]).mean()))
    trials.append(row)
print(json.dumps(trials,indent=2))
