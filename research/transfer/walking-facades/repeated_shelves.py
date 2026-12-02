"""Fit projecting horizontal surfaces only where each repeated station has planar support."""
import json
from pathlib import Path

import numpy as np

from repeating_frontage import points


def surfaces(row, data, length):
    x,d,z=points(data,length)
    results=[]
    radius=min(3,row["pitch_m"]*.42)
    for center in row["centers_m"]:
        patch=(abs(x-center)<radius)&(d>.27)&(abs(z-row["level_m"])<.5)
        if patch.sum()<40:continue
        height=np.median(z[patch]);fit=patch&(abs(z-height)<.095)
        if fit.sum()<.68*patch.sum():continue
        left,right=np.quantile(x[fit],[.025,.975])
        front=np.quantile(d[fit],.97)
        if right-left<.6 or front<.55:continue
        # Require material across the full plan, including the outer third.
        grid=np.histogram2d(x[fit],d[fit],bins=(np.linspace(left,right,5),np.linspace(.28,front,4)))[0]
        if np.count_nonzero(grid)>=10 and np.count_nonzero(grid[:,-1])>=3:
            results.append(dict(start_m=float(left),end_m=float(right),height_m=float(height),
                                outward_m=float(front),plane_returns=int(fit.sum())))
    if len(results)<3:return []
    widths=[p["end_m"]-p["start_m"] for p in results]
    if np.ptp(widths)>.60*np.median(widths):return []
    return results


if __name__=="__main__":
    directory=Path(__file__).parent
    root=Path("build/wall-observability")
    edges=json.loads((root/"edges.json").read_bytes())["features"]
    rows=json.loads((directory/"repeating-frontage.json").read_bytes())["rows"]
    output=[]
    with np.load(root/"primary_lidar.npz") as primary:
        for row in rows:
            k=row["edge"]
            projections=surfaces(row,primary[k],edges[k]["length_m"])
            if projections:
                output.append(dict(edge=k,features=projections,older=row["older"]))
    print(json.dumps(output,indent=2))
