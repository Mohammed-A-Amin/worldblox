"""Find shallow horizontal surfaces extending out of a registered wall plane."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.signal import find_peaks


def fit(data,edge,eave):
    x,d,z,cls,first,last=data.T
    mask=(x>0)&(x<edge["length_m"])&(d>-.25)&(d<2)&(z>eave-9)&(z<eave-.6)&((cls==6)|((cls==1)&(first==1)&(last==1)))
    x,d,z=x[mask],d[mask],z[mask]
    bins=np.arange(eave-9,eave-.5,.08)
    hist=np.histogram(z,bins)[0]
    peaks=find_peaks(hist,prominence=15,distance=4)[0]
    offers=[]
    for peak in peaks:
        height=bins[peak]+.04
        near=abs(z-height)<.095
        stations=[]
        for k in range(int(edge["length_m"]/.5)):
            use=near&(x>=.5*k)&(x<.5*(k+1))
            depths=d[use]
            if len(depths)<5 or np.quantile(depths,.15)>.50 or np.ptp(depths)<.2:
                continue
            stations.append([k,np.quantile(depths,.90),np.median(z[use])])
        if not stations: continue
        seq=np.asarray(stations)
        for group in np.split(seq,np.where(np.diff(seq[:,0])>1)[0]+1):
            if len(group)<5:continue
            depth=np.median(group[:,1]);low=(group[0,0]+.5)*.5;high=(group[-1,0]+.5)*.5
            if depth<.20 or np.quantile(abs(group[:,1]-depth),.8)>.4:continue
            offers.append(dict(start_m=low,end_m=high,outward_m=float(depth),
                               height_m=float(np.median(group[:,2])),stations=len(group)))
    return offers


if __name__=="__main__":
    root=Path("build/wall-observability")
    edges=json.loads((root/"edges.json").read_bytes())["features"]
    primary=np.load(root/"primary_lidar.npz")
    result=[]
    for key in sys.argv[1:]:
        a=primary[key];top=np.quantile(a[:,2],.95)
        result.append(dict(edge=key,high_reference_m=float(top),features=fit(a,edges[key],top)))
    print(json.dumps(result,indent=2))
