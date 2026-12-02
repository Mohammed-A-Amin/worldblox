"""Grade transfer planes against hidden-strip LiDAR and the exported pavement and terrain."""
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
grid=Grid()
_,s,_=load_map(grid,Path('.cache/osm'))
m=json.loads((base/'manifest.json').read_bytes())
org=np.array(m['assembled_origin_east_up_south_m'])
scene=trimesh.load_scene(base/'campus.glb',process=False)
screen=json.loads((HERE/'landing-transfer.json').read_bytes())
rows=json.loads((HERE/'low-paving-cli-contacts.json').read_bytes())['rows']
result=[]
for group in s.entrances.values():
    for d in group:
        if d.node not in (12752956755,12865714328):continue
        row=next(r for r in rows if r['node']==d.node)
        hold=min(t['strip'] for r in screen if r['node']==d.node for t in r['tests'])
        p=extract(grid,Point(d.origin).buffer(3),'CA_AlamedaCo_3_2021',classes=(0,1,2,6),point_source_ids=True)
        x,z=(p[:,:2]-d.origin)@d.axis,(p[:,:2]-d.origin)@d.normal
        p=p[(p[:,3]==p[:,4])&(abs(p[:,2]-row['threshold'])<.65)&(abs(x)<=d.width/2+.25)&(z>=.05)&(z<=1.55)]
        fit=measurements(d,p,np.flatnonzero(p[:,5]!=hold))
        test=p[p[:,5]==hold];xy=test[:,:2]
        x,z=(xy-d.origin)@d.axis,(xy-d.origin)@d.normal
        pred=fit['sill_m']+x*fit['side_slope']+(z-.08)*fit['out_slope']
        layers={}
        for suffix in ('_ground','_concrete_'):
            h=np.full(len(x),np.nan)
            for n in scene.graph.nodes_geometry:
                if suffix not in n:continue
                t,k=scene.graph[n];off=org+t[:3,3]
                mesh=scene.geometry[k]
                if ((mesh.bounds[0,[0,2]]+off[[0,2]])>xy.max(axis=0)).any() or ((mesh.bounds[1,[0,2]]+off[[0,2]])<xy.min(axis=0)).any():continue
                h=np.fmax(h,mesh_heights(mesh,xy-off[[0,2]])+off[1])
            layers[suffix]=h
        terrain,road=layers.values();use=np.isfinite(road)&np.isfinite(terrain)
        gap=pred[use]-terrain[use]
        result.append(dict(node=d.node,name=row['name'],hold=hold,fit=fit,material='concrete',grade=row['threshold'],probes=int(use.sum()),buried=int((gap<=0).sum()),clearance_range_m=[gap.min(),gap.max()],mae_before_m=np.abs(road[use]-test[use,2]).mean(),mae_plane_m=np.abs(pred[use]-test[use,2]).mean()))
print(json.dumps(result,indent=2))
