"""Locate repeating beam and column fronts using a documented spacing prior and a surveyed wall frame."""
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import theilslopes


def fit(data, length, column_pitch, column_width):
    x,d,z,cl,f,l=data.T
    use=(x>0)&(x<length)&(d>-.4)&(d<1.6)&((cl==6)|((cl==1)&(f==1)&(l==1)))
    x,d,z=x[use],d[use],z[use]
    plane_bins=np.arange(0,length,.75)
    stations=[];depths=[]
    low,high=np.quantile(z,[.05,.95])
    # Omit ground and roof; the exterior framing defines the outer facade plane.
    middle=(z>low+3)&(z<high-2)
    for s in plane_bins:
        samples=d[middle&(abs(x-s)<.375)]
        if len(samples)>=8:
            stations.append(s);depths.append(np.median(samples))
    if len(stations)<6:
        return None
    slope,offset,*_=theilslopes(depths,stations)
    near=abs(d-(slope*x+offset))<.35
    bins=np.arange(np.floor(low)-.5,np.max(z)+.21,.1)
    counts=np.histogram(z[near],bins)[0]
    peaks=find_peaks(counts,distance=25,prominence=max(25,np.max(counts)*.025))[0]
    levels=[]
    for p in peaks:
        h=bins[p]+.05
        points=near&(abs(z-h)<.21)
        if len(np.unique(np.floor(x[points]/2)))>=.65*length/2:
            levels.append(float(np.median(z[points])))
    if len(levels)<3:
        return None
    caps=(z>levels[-1]+1)&(z<levels[-1]+3)
    grid=np.arange(0,length+.16,.15)
    h=np.histogram(x[caps],grid)[0]
    smoothed=np.convolve(h,np.ones(7)/7,mode="same")
    peaks=find_peaks(smoothed,distance=int(.78*column_pitch/.15),prominence=.2*max(smoothed))[0]
    centers=[];tops=[]
    for p in peaks:
        samples=caps&(abs(x-(grid[p]+.075))<column_width*.65)
        if samples.sum()<20:continue
        centers.append(float(np.median(x[samples])))
        tops.append(float(np.median(z[samples])))
    band=np.any(abs(z[:,None]-np.array(levels[1:]))<.12,axis=1)
    coordinates=[];front=[]
    for s in plane_bins:
        ds=d[band&(abs(x-s)<.375)]
        if len(ds)>=8:
            coordinates.append(s);front.append(np.quantile(ds,.90))
    slope,offset,*_=theilslopes(front,coordinates)
    return dict(frontal_depth_slope=float(slope),frontal_depth_offset=float(offset),levels_m=levels,
                measured_column_centers_m=centers,cap_heights_m=tops,column_width_m=column_width,
                documented_pitch_m=column_pitch)



if __name__=="__main__":
    root=Path("build/wall-observability")
    edges=json.loads((root/"edges.json").read_bytes())["features"]
    with np.load(root/"primary_lidar.npz") as p:
        print(json.dumps({k:fit(p[k],edges[k]["length_m"],27*.3048,7.25*.3048)
                          for k in ("w24024502-e0001","w24024502-e0004")},indent=2))
