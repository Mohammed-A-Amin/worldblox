"""Compare the exported treads with two surveys along and across a mapped staircase."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from returns_fit import extract
from worldblox.grid import Grid


def run():
    root=Path(__file__).parent
    match=json.loads((root/'evans-stair-ownership.json').read_bytes())
    line=LineString(match['ends'])
    a,b=np.array(line.coords)
    u=(b-a)/line.length
    v=u[::-1]*[-1,1]
    base=np.array([t['top_m'] for t in match['treads']])
    points=[]
    for flight in match['treads'][0]['observations']:
        cloud=extract(Grid(),line.buffer(match['width_m']/2,cap_style='flat'),flight,classes=(0,1,2,6,8),point_source_ids=True)
        s=(cloud[:,:2]-a)@u
        t=(cloud[:,:2]-a)@v
        idx=np.clip((s/line.length*len(base)).astype(int),0,len(base)-1)
        use=(abs(cloud[:,2]-base[idx])<2)&(cloud[:,3]==cloud[:,4])
        points.append(np.column_stack((s[use],t[use],cloud[use,2],idx[use],cloud[use,5])))
    train,test=points
    # Only change treads with returns spread across both axes, and a consistent height.
    fits={}
    for i in range(len(base)):
        rows=train[train[:,3]==i]
        if len(rows)<6 or np.ptp(rows[:,0])<.10 or np.ptp(rows[:,1])<.25:continue
        z=rows[:,2]
        fits[i]=dict(n=len(rows),level_m=float(np.median(z)),spread_m=float(np.quantile(z,.9)-np.quantile(z,.1)),
                     width_m=float(np.ptp(rows[:,1])),run_m=float(np.ptp(rows[:,0])),strips=np.unique(rows[:,4]).astype(int).tolist())
    held=[]
    for i,fit in fits.items():
        rows=test[test[:,3]==i]
        if len(rows):
            held.append(dict(tread=i,count=len(rows),base_abs_m=abs(rows[:,2]-base[i]).tolist(),
                        fitted_abs_m=abs(rows[:,2]-fit['level_m']).tolist()))
    return dict(fits=fits,older=held,primary_counts=np.bincount(train[:,3].astype(int),minlength=len(base)).tolist(),
                along_center_samples=[dict(station_m=round(float(s),2),heights=train[(abs(train[:,0]-s)<.05)&(abs(train[:,1])<.36),2].round(2).tolist()) for s in np.arange(2.5,4.3,.10)])


if __name__=='__main__':print(json.dumps(run(),indent=2))
