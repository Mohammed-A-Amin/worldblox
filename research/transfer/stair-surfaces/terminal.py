"""Extend a stair profile from the grade of the first observed part of its linked path."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import theilslopes


if __name__=="__main__":
    cells,approach,out = map(Path,sys.argv[1:])
    stair,=json.loads(cells.read_bytes())
    obs=np.asarray(json.loads(approach.read_bytes())["flights"]["primary"])
    bins=np.floor(obs[:,0]/.5).astype(int)
    local=[np.median(obs[bins==b][:,[0,3]],axis=0) for b in np.unique(bins) if b%2==0 and b<9]
    if len(local)<3:
        raise ValueError("At least three occupied approach stations are required")
    d,h=np.array(local).T
    slope,intercept,*_ = theilslopes(h,d,method="joint")
    stair["terminal_height_m"]=float(intercept)
    print(json.dumps(dict(fit_stations_m=d.tolist(),heights_m=h.tolist(),slope=float(slope),
                          inferred_join_m=float(intercept)),indent=2))
    out.write_text(json.dumps([stair]))
