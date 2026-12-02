"""Count independent passes and point coverage in the newly inferred strip at the Magnes."""
from pathlib import Path
import json
import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from doorway_returns import HERE, extract
from worldblox.grid import Grid
from worldblox.mapdata import load_map

def run(folder):
    grid=Grid()
    _,s,_=load_map(grid,Path('.cache/osm'))
    record,=json.loads((folder/'landing-joins.json').read_bytes())
    row=next(r for r in json.loads((HERE/'landing-clearance.json').read_bytes()) if r['node']==record['node'])
    door=next(d for ds in s.entrances.values() for d in ds if d.node==row['node'])
    walk=next(f for f in s.features if f.id==record['way'])
    ends=door.origin+np.array([[-.5],[.5]])*door.width*door.axis
    apron=Polygon([*ends,*(ends+record['join_depth_m']*door.normal)[::-1]]).difference(walk.geometry)
    stats={}
    for dataset in ('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'):
        p=extract(grid,apron,dataset,classes=(0,1,2,6),point_source_ids=True)
        p=p[(p[:,3]==p[:,4])&(abs(p[:,2]-row['grade'])<.65)]
        x,z=(p[:,:2]-door.origin)@door.axis,(p[:,:2]-door.origin)@door.normal
        fit=row['fit'];h=fit['sill_m']+x*fit['side_slope']+(z-.08)*fit['out_slope']
        stats[dataset]=dict(returns=len(p),strip_ids=np.unique(p[:,5]).tolist(),mean_abs_m=float(abs(h-p[:,2]).mean()) if len(p) else None)
    return dict(join=record,surface_measurements=stats)

if __name__=='__main__':
    import sys
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
