"""Test evenly spaced and landing-aware stair profiles against an independent flight."""
import json
from pathlib import Path
import sys
import numpy as np


def profile(samples, length, count, variable, terminal_height=None):
    points = np.asarray(samples)
    bucket = np.floor(points[:,0]/.22).astype(int)
    cells = np.array([np.median(points[bucket==i],axis=0) for i in np.unique(bucket)])
    # Sample a running median in distance to suppress isolated off-level echoes.
    x,z = cells.T
    med = np.array([np.median(z[np.abs(x-v)<.45]) for v in x])
    direction = np.sign(np.median(med[-3:])-np.median(med[:3]))
    mono = direction*np.maximum.accumulate(direction*med)
    if terminal_height is not None:
        # Linked ground can bound a terminal stair interval hidden in this flight.
        if x[-1] >= length or direction*(terminal_height-mono[-1]) < 0:
            raise ValueError("Endpoint observation conflicts with the fitted stair direction")
        x=np.r_[x,length]
        mono=np.r_[mono,terminal_height]
    station = np.linspace(0,length,count+1)
    if variable:
        support = np.unique(np.r_[0,x,length])
        h = np.interp(support,x,mono)
        # Boundaries halfway between adjacent elevation levels leave a horizontal
        # landing intact when consecutive survey stations share an elevation.
        lim = np.linspace(h[0],h[-1],count)
        levels = (lim[1:] + lim[:-1])/2
        where = np.searchsorted(direction*h,direction*levels)
        pos = np.interp(levels*direction,h*direction,support)
        if len(pos) and np.all((where>0)&(where<len(support))):
            station = np.r_[0,pos,length]
    center = (station[1:] + station[:-1])/2
    heights = np.interp(center,x,mono)
    indices = np.clip(np.searchsorted(station,points[:,0],side="right")-1,0,count-1)
    for i in range(count):
        hits = points[indices==i,1]
        if len(hits)>=2:
            heights[i] = np.median(hits)
    if terminal_height is not None and not np.any(indices==count-1):
        heights[-1]=terminal_height
    return station,heights


def trial(data,raw,results):
    sites = {r["feature"]:r for r in raw}
    methods = {r["feature"]:r for r in results["rows"]}
    rows = []
    for rec in data:
        key = rec["feature"]
        if key not in sites or not rec["older"] or "repeated_riser" not in methods[key]:
            continue
        older = np.asarray(rec["older"])
        length = rec["length_m"]
        for count,variable in [(rec["count"],False),(methods[key]["repeated_riser"],False),
                               (methods[key]["repeated_riser"],True)]:
            bounds,heights = profile(sites[key]["samples"],length,count,variable)
            idx = np.clip(np.searchsorted(bounds,older[:,0]/rec["count"]*length,side="right")-1,0,count-1)
            delta = abs(heights[idx]-older[:,1])
            rows.append(dict(feature=key,count=count,variable=variable,points=len(delta),mae_m=float(delta.mean()),
                             p90_m=float(np.quantile(delta,.9)),within15cm=int((delta<=.15).sum()),
                             min_run_m=float(np.diff(bounds).min()),max_run_m=float(np.diff(bounds).max()),
                             boundaries_m=bounds.tolist(),heights_m=heights.tolist()))
    return rows


if __name__=="__main__":
    print(json.dumps(trial(*[json.loads(Path(v).read_bytes()) for v in sys.argv[1:]]),indent=2))
