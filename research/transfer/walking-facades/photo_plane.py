"""Estimate a facade homography from architectural vanishing points and a metric corner."""
import json
from pathlib import Path
import sys
import numpy as np


def vanishing(segments):
    endpoints=np.asarray(segments).reshape(-1,2,2)
    homogeneous=np.concatenate((endpoints,np.ones((*endpoints.shape[:2],1))),axis=2)
    lines=np.cross(homogeneous[:,0],homogeneous[:,1])
    lines/=np.linalg.norm(lines[:,:2],axis=1)[:,None]
    v=np.linalg.lstsq(lines[:,:2],-lines[:,2],rcond=None)[0]
    return v


def camera(rec):
    vx=vanishing(rec["horizontal_segments"]);vz=vanishing(rec["vertical_segments"])
    center=np.asarray(rec["size_px"])/2
    f2=-(vx-center)@(vz-center)
    if f2<=0:raise ValueError("Inconsistent perpendicular vanishing directions")
    f=np.sqrt(f2)
    K=np.array([[f,0,center[0]],[0,f,center[1]],[0,0,1]])
    def ray(p): return np.linalg.solve(K,[*p,1])
    right=-ray(vx);right/=np.linalg.norm(right)
    up=ray(vz);up/=np.linalg.norm(up)
    low=ray(rec["west_corner_belt_px"]);high=ray(rec["west_corner_eave_px"])
    dh=rec["assumed_eave_m"]-rec["assumed_belt_m"]
    distances=np.linalg.lstsq(np.stack((high,-low),axis=1),dh*up,rcond=None)[0]
    if min(distances)<0:
        up=-up;distances=-distances
    H=K@np.stack((right,up,low*distances[1]),axis=1)
    return H,vx,vz,f


def fit(rec,west=20.6884658777):
    H,vx,vz,f=camera(rec)
    def local(p):
        q=np.linalg.solve(H,[*p,1]);return [west-q[0]/q[2],rec["assumed_belt_m"]+q[1]/q[2]]
    items=[]
    for window in rec["openings"]:
        pts=np.array([local(p) for p in window["corners"]])
        a,b=np.sort([pts[[0,3],0].mean(),pts[[1,2],0].mean()])
        bottom,top=np.sort([pts[[0,1],1].mean(),pts[[2,3],1].mean()])
        items.append(dict(style=window["type"],bounds=[a,bottom,b,top]))
    return dict(horizontal_vp=vx.tolist(),vertical_vp=vz.tolist(),estimated_focal_px=f,
                inferred_openings=items)


if __name__=="__main__":
    print(json.dumps(fit(json.loads(Path(sys.argv[1]).read_bytes())),indent=2))
