"""Compare candidate stair surfaces with independent lower returns and measure edge transitions."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from audit import read_heights
from deck import fit,stair_profile


def run(base,out,cache):
    grid=Grid(json.loads((out/"manifest.json").read_bytes())["bounds_wsen"]);_,sc,_=load_map(grid,Path(".cache/osm"))
    features={f.id:f for f in sc.features}
    old=np.load(cache/"library-1.npy");primary=np.load(cache/"library-0.npy")
    stair=features["w184900414"].centerline;xy=shapely.points(old[:,:2])
    station=shapely.line_locate_point(stair,xy);distance=shapely.distance(stair,xy)
    refs=[]
    for s in np.arange(.25,stair.length,.5):
        take=(abs(station-s)<=.25)&(distance<.65)
        if not take.any():continue
        ids=np.flatnonzero(take)
        lowest=ids[np.argmin(old[ids,2])]
        refs.append(old[lowest,:3])
    refs=np.array(refs)
    # Restrict to the finite flight, excluding points beyond the clamped endpoint.
    xy=refs[:,:2]
    layers={"ground","concrete","asphalt","pavers"}
    score={}
    for label,folder in (("before",base),("after",out)):
        h=read_heights(folder,xy,layers)
        score[label]=dict(mae_m=float(np.mean(abs(h-refs[:,2]))),errors_m=(h-refs[:,2]).tolist())
    score["reference_bins"]=len(refs)
    score["primary_strip_holdouts"]={}
    for strip in np.unique(primary[:,5]):
        pts=primary[primary[:,5]!=strip]
        st,h=fit(stair,pts)
        try:edges,hs=stair_profile(stair,pts,st,h)
        except ValueError:continue
        q=primary[primary[:,5]==strip]
        loc=shapely.points(q[:,:2]);station=shapely.line_locate_point(stair,loc)
        mask=(shapely.distance(stair,loc)<.55)&(station>.15)&(station<stair.length-.15)
        z=q[mask,2];hpred=hs[np.clip(np.searchsorted(edges,station[mask])-1,0,len(hs)-1)]
        score["primary_strip_holdouts"][str(int(strip))]=dict(treads=len(hs),returns=len(z),
              within_12cm=int((abs(hpred-z)<.12).sum()),median_error_m=float(np.median(abs(hpred-z))))
    write=out/"stair-readback.json";write.write_text(json.dumps(score,indent=2)+"\n")
    print(score)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","out","cache"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
