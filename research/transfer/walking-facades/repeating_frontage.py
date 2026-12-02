"""Find regular runs of occupied station intervals at fixed facade elevations."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

STEP = .20


def points(data, length):
    x,d,z,c,f,l=data.T
    keep=(x>0)&(x<length)&(d>-.4)&(d<1.65)&((c==6)|((c==1)&(f==1)&(l==1)))
    return x[keep],d[keep],z[keep]


def runs(x,z,length):
    low,high=np.quantile(z,[.05,.995])
    edges=np.arange(0,length+STEP,STEP)
    for level in np.arange(low+2.5,high+.5,.5):
        mask=abs(z-level)<.35
        if mask.sum()<40:continue
        h=np.histogram(x[mask],edges)[0]
        profile=gaussian_filter1d(h.astype(float),1.5)
        peaks=find_peaks(profile,distance=6,prominence=max(1.,.14*profile.max()))[0]
        if len(peaks)<4:continue
        stations=(peaks+.5)*STEP
        gaps=np.diff(stations)
        for start in range(len(peaks)-3):
            stop=start+4
            while stop<=len(peaks):
                distances=gaps[start:stop-1]
                pitch=np.median(distances)
                if min(distances)<2 or max(abs(distances-pitch))>max(.30,.10*pitch):break
                if stop==len(peaks) or abs(gaps[stop-1]-pitch)>max(.30,.10*pitch):
                    subset=peaks[start:stop]
                    valleys=np.array([profile[a:b+1].min() for a,b in zip(subset,subset[1:])])
                    if valleys.max()<.55*min(profile[subset]):
                        yield dict(centers_m=stations[start:stop].tolist(),pitch_m=float(pitch),
                                   level_m=float(level),prominence=float(min(profile[subset])-valleys.max()))
                stop+=1


def controls(row,x,z):
    centers=np.array(row["centers_m"]);midpoints=(centers[:-1]+centers[1:])/2
    half=min(.70,row["pitch_m"]*.15)
    s=x[abs(z-row["level_m"])<.45]
    def counts(stations):return [int((abs(s-c)<half).sum()) for c in stations]
    return dict(peaks=counts(centers),midpoints=counts(midpoints))


def main():
    root=Path("build/wall-observability")
    edges=json.loads((root/"edges.json").read_bytes())["features"]
    rows=[]
    eligible=0
    with np.load(root/"primary_lidar.npz") as primary,np.load(root/"evaluation_only_lidar.npz") as older:
        for k,e in edges.items():
            if e["ring"]!="exterior" or len(e["members"])!=1 or e["length_m"]<10:continue
            x,_,z=points(primary[k],e["length_m"])
            if len(x)<100:continue
            eligible+=1
            candidates=list(runs(x,z,e["length_m"]))
            if not candidates:continue
            row=max(candidates,key=lambda r:(len(r["centers_m"]),r["prominence"]))
            ox,_,oz=points(older[k],e["length_m"])
            rows.append(dict(edge=k,**row,older=controls(row,ox,oz)))
    print(json.dumps(dict(eligible=eligible,rows=rows),indent=2))


if __name__=="__main__":
    main()
