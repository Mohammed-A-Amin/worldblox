"""Find repeated compact high returns along a facade without a photo or a named elevation."""
import argparse
import json
from pathlib import Path
import numpy as np


def chains(x,n,z,low,depth):
    mask=(z>=low)&(z<low+.36)&(n>=depth)&(n<depth+1.2)
    indices=np.flatnonzero(mask)
    indices=indices[np.argsort(x[indices])]
    groups=np.split(indices,np.flatnonzero(np.diff(x[indices])>.55)+1)
    peaks=[]
    for g in groups:
        if len(g)>=3 and .06<np.ptp(x[g])<.90:
            peaks.append([np.median(x[g]),np.median(n[g]),np.median(z[g])])
    p=np.asarray(peaks)
    if len(p)<6:
        return
    for start in range(len(p)-5):
        pitch=p[start+1,0]-p[start,0]
        if not 1.15<pitch<6:
            continue
        end=start+2
        while end<len(p) and abs(p[end,0]-p[end-1,0]-pitch)<.15*pitch:
            end+=1
        seq=p[start:end]
        if len(seq)>=6 and np.ptp(seq[:,2])<.3:
            trend=np.polyfit(seq[:,0],seq[:,1],1)
            if max(abs(seq[:,1]-np.polyval(trend,seq[:,0])))<.25:
                yield seq


def support(data,seq):
    x,n,z=data
    mid=(seq[:-1]+seq[1:])/2
    def count(positions):
        counts=[]
        for a,b,c in positions:
            counts.append(int(np.sum((abs(x-a)<.35)&(abs(n-b)<.45)&(abs(z-c)<.24))))
        return np.array(counts)
    peaks,spaces=count(seq),count(mid)
    return dict(hit_centers=int(sum(peaks>0)),centers=len(seq),peak_returns=int(peaks.sum()),
                gap_returns=int(spaces.sum()),gaps=len(mid))


def scan(primary):
    x,n,z=primary
    if len(z)<40:
        return []
    ceiling=np.quantile(z,.995)
    viable=[]
    for low in np.arange(ceiling-2.5,ceiling+.7,.2):
        for depth in np.arange(-.4,3.7,.7):
            for seq in chains(x,n,z,low,depth):
                if any(len(other)>=len(seq) and other[0,0]-.45<=seq[0,0] and
                       other[-1,0]+.45>=seq[-1,0] and abs(other[:,2].mean()-seq[:,2].mean())<.35
                       for other in viable):
                    continue
                evidence=support(primary,seq)
                if evidence["peak_returns"]>4*max(1,evidence["gap_returns"]):
                    viable.append(seq)
    return sorted(viable,key=len,reverse=True)


def read(path):
    with np.load(path) as data:
        return [data[key] for key in ("st","side","z")]


def run(folder,out):
    rows=[]
    seen=0
    for path in sorted(folder.glob("*-0-*.npz")):
        name,wall=path.stem.rsplit("-0-",1)
        if name=="valley-wide":
            continue
        seen+=1
        primary=read(path)
        candidates=scan(primary)
        if not candidates:
            continue
        older=read(folder/f"{name}-1-{wall}.npz")
        # Score the strongest primary run per wall before inspecting the reference flight.
        seq=candidates[0]
        rows.append(dict(name=name,wall=int(wall),points=seq.tolist(),
                    primary=support(primary,seq),older=support(older,seq)))
    report=dict(walls=seen,candidates=rows)
    out.write_text(json.dumps(report,indent=2)+"\n")
    for row in rows:
        print(row["name"],row["wall"],row["primary"]["centers"],row["older"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    run(args.folder,args.out)
