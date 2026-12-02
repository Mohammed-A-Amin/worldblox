"""Probe water and landscaping above the interior of reconstructed footbridge decks."""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
import trimesh
from anchor_trial import connections,read_heights
from worldblox.experiment import mesh_heights


def run(base,out,cache,spacing=.12,inset=.05):
    if spacing<=0 or inset<0:raise ValueError("spacing must be positive and inset nonnegative")
    _,net,_,_=connections(base,Path(".cache/osm"))
    report={}
    for fid,row in json.loads((out/"auto-bridge-grade.json").read_bytes()).items():
        if row["status"]!="packaged":continue
        f=net[fid];w,n,e,s=f.geometry.bounds
        x,z=np.meshgrid(np.arange(w,e,spacing),np.arange(n,s,spacing));keep=shapely.contains_xy(f.geometry.buffer(-inset),x,z)
        xy=np.column_stack((x[keep],z[keep]));r=report[fid]={}
        for name,folder in (("before",base),("after",out)):
            deck=read_heights(folder,xy,{"wood"})
            water=read_heights(folder,xy,{"water"})
            grass=read_heights(folder,xy,{"grass","ground"})
            valid=np.isfinite(deck);wet=valid&np.isfinite(water)
            r[name]=dict(deck_samples=int(valid.sum()),water_samples=int(wet.sum()),water_above_1cm=int((water>deck+.01).sum()),
                         max_water_above_m=float(max(0,np.max(water[wet]-deck[wet]))) if wet.any() else None,
                         landscape_above_3cm=int((grass>deck+.03).sum()))
    filename="deck-exposure.json" if (spacing,inset)==(.12,.05) else f"deck-exposure-{spacing:g}-{inset:g}.json"
    (out/filename).write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","out","cache"):p.add_argument(k,type=Path)
    p.add_argument("--spacing",type=float,default=.12)
    p.add_argument("--inset",type=float,default=.05)
    run(**vars(p.parse_args()))
