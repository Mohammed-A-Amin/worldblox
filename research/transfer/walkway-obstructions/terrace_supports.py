"""Locate vertical terrace faces with both height and depth extent; check a second survey."""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.signal import find_peaks

from terrace_apertures import geometry
from terrace_rays import FLIGHTS


def detect():
    _,_,host,line,level=geometry()
    corners=np.asarray(line.simplify(.2).coords);center=np.array(line.centroid.coords[0]);sides=[]
    clouds=[np.load(Path('build/evans-terrace-rays')/(k+'.npz'))['body'] for k in FLIGHTS]
    for i,(a,b) in enumerate(zip(corners,corners[1:])):
        length=np.linalg.norm(b-a);u=(b-a)/length;v=u[::-1]*[-1,1]
        if (a-center)@v<0:v=-v
        data=[]
        for cloud in clouds:
            st=(cloud[:,:2]-a)@u;dt=(cloud[:,:2]-a)@v
            use=(dt>.85)&(dt<3.05)&shapely.contains_xy(host.buffer(.10),*cloud[:,:2].T)
            data.append(np.column_stack((st[use],dt[use],cloud[use,2]-level)))
        primary,older=data
        grid=np.arange(.5,length-.49,.04)
        score=[];records=[]
        for s in grid:
            rows=primary[abs(primary[:,0]-s)<.09]
            weight=0
            if len(rows)>=5:
                d,z=np.ptp(rows[:,1:],axis=0)
                if d>=.42 and z>=.8 and np.linalg.eigvalsh(np.cov(rows[:,1:].T)).min()>=.012:
                    weight=len(rows)*min(z,1.8)*min(d,1.7)
            score.append(weight)
        peaks,_=find_peaks(score,height=1,distance=13)
        for k in peaks:
            s=grid[k];p=primary[abs(primary[:,0]-s)<.09]
            extent=np.array([p[:,1:].min(axis=0),p[:,1:].max(axis=0)])
            test=older[(older[:,1:]>=extent[0]-.15).all(axis=1)&(older[:,1:]<=extent[1]+.15).all(axis=1)&(abs(older[:,0]-s)<.18)]
            records.append(dict(station_m=round(float(np.median(p[:,0])),2),extent_depth_height_m=extent.round(2).tolist(),
                                points=len(p),older_near_face=len(test)))
        sides.append(dict(side=i,faces=records))
    return sides


if __name__=='__main__':print(json.dumps(detect(),indent=2))
