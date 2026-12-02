"""Detect facade intervals with exposed lower-floor returns inside an upper footprint."""
import numpy as np
import shapely
from shapely.geometry import Polygon


def bays(line,host,cloud,foot):
    corners=np.array(line.simplify(.2).coords)
    center=np.array(line.centroid.coords[0]);result=[]
    inside=shapely.contains_xy(host.buffer(-.45),*cloud[:,:2].T)
    for side,(a,b) in enumerate(zip(corners,corners[1:])):
        length=np.linalg.norm(b-a)
        if length<10:continue
        d=(b-a)/length;v=d[::-1]*[-1,1]
        if (a-center)@v<0:v=-v
        axis=(cloud[:,:2]-a)@d;offset=(cloud[:,:2]-a)@v;z=cloud[:,2]
        front=(axis>0)&(axis<length)&(offset>0)&(offset<5)
        low=front&inside&(abs(z-foot(cloud[:,:2]))<2.1)
        if low.sum()<100:continue
        # Quantized mode on each straight frontage permits different site levels.
        bins=np.floor(z[low]/.12).astype(int);keys,counts=np.unique(bins,return_counts=True)
        level=(keys[counts.argmax()]+.5)*.12
        floor=front&inside&(abs(z-level)<.13)
        body=front&(offset>.25)&(z>level+.65)&(z<level+2.45)
        upper=front&(z>level+3)&(z<level+9)
        edges=np.arange(.5,length-.49,.4)
        if len(edges)<3:continue
        def hist(mask):return np.histogram(axis[mask],edges)[0]
        valid=(hist(floor)>=2)&(hist(body)<=1)&(hist(upper)>=2)
        runs=np.split(np.flatnonzero(valid),1+np.flatnonzero(np.diff(np.flatnonzero(valid))!=1))
        for run in runs:
            if len(run)<4:continue
            lo,hi=edges[run[0]],edges[run[-1]+1]
            mid=a+d*(lo+hi)/2
            outer=shapely.LineString([mid,mid+v*7]).intersection(host).length
            if not 1.<outer<5.:continue
            # Opening reaches the existing covered corridor, even on a serrated upper facade.
            poly=Polygon([a+d*s+v*t for s,t in [(lo,-.35),(hi,-.35),(hi,6),(lo,6)]])
            result.append((poly,dict(side=side,length_m=hi-lo,floor_m=float(np.median(z[floor&(axis>=lo)&(axis<hi)])),
                                     midpoint=mid.tolist(),outward=v.tolist(),outer_m=outer)))
    return result
