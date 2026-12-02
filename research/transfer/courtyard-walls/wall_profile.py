"""Cross-strip check for height-dependent wall relief on the surveyed courtyard face."""
import json
from pathlib import Path
import sys
import numpy as np
from shapely.geometry import LineString
from worldblox.grid import Grid

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'return-roofs'))
from returns_fit import extract

edges=json.loads(Path('build/wall-observability/edges.json').read_bytes())
key='r18934-e0030'
e=edges['features'][key]
start,axis,normal=map(np.asarray,[e['start'],e['axis'],e['outward']])
line=LineString([start,start+e['length_m']*axis])
cloud=extract(Grid(),line.buffer(3),edges['flights']['primary_lidar']['dataset'],point_source_ids=True)
station=(cloud[:,:2]-start)@axis
depth=(cloud[:,:2]-start)@normal
use=(station>=2)&(station<e['length_m']-2)&(cloud[:,2]>=80)&(cloud[:,2]<86)&(cloud[:,3]==1)&(cloud[:,4]==1)
station,depth,z,strip=station[use],depth[use],cloud[use,2],cloud[use,5]
result=[]
for held in np.unique(strip):
    train=strip!=held
    peak=np.argmax(np.histogram(depth[train],bins=60,range=(-3,3))[0])*.1-2.95
    # The tight band defines this particular wall surface. Report raw coverage separately.
    face=abs(depth-peak)<.4
    c=np.floor(station).astype(int)
    level=np.floor(z*2).astype(int)
    t=train&face
    slope,bias=np.polyfit(station[t],depth[t],1)
    residual=depth-(bias+slope*station)
    levels={}
    for h in np.unique(level[t]):
        s=t&(level==h)
        v=[np.median(residual[s&(c==j)]) for j in np.unique(c[s])]
        if len(v)>=5:
            levels[h]=np.median(v)
    plain=[];stepped=[]
    for h,delta in levels.items():
        sel=(~train)&face&(level==h)
        for j in np.unique(c[sel]):
            r=np.median(residual[sel&(c==j)])
            plain.append(abs(r));stepped.append(abs(r-delta))
    result.append(dict(held_strip=int(held),held_raw=int((~train).sum()),held_wall_points=int((~train&face).sum()),
                       paired_bins=len(plain),plain_mae_m=np.mean(plain),height_profile_mae_m=np.mean(stepped),
                       trained_half_metre_offsets_m={str(h/2):float(v) for h,v in levels.items()}))
print(json.dumps(result,indent=2))
