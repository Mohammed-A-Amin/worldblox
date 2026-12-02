"""Fuse a matched satellite height with the floor-count prior of a building shell."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import shapely

from worldblox import build, buildings
from worldblox.export import write_json

sys.path.insert(0,str(Path("research/transfer/roof-creases").resolve()))
import trial as roof_planes

load_original=build.load_map
records={}

def load(grid,cache,**kwargs):
    features,scenery,sources=load_original(grid,cache,**kwargs)
    atlas=json.loads(atlas_extract.read_bytes())
    if list(grid.bounds)!=atlas["bounds"]:
        raise ValueError("Provide an Atlas extract for this bounding box")
    rows=atlas["rows"]
    polygons=[shapely.transform(shapely.from_wkb(bytes.fromhex(r["geometry"])),grid.project,interleaved=False) for r in rows]
    index=shapely.STRtree(polygons)
    candidates={}
    for fid,p,t in features:
        levels=buildings._meters(t.get("building:levels"))
        if (not levels or "height" in t or "building:part" in t or not grid.polygon.covers(p)
                or t.get("building") in {"roof","carport","bridge"}):
            continue
        scores=[]
        for i in index.query(p):
            other=polygons[i]
            if not other.is_valid or not other.area: continue
            shared=p.intersection(other).area
            scores.append((shared/(p.area+other.area-shared),int(i)))
        scores.sort(reverse=True)
        if scores and scores[0][0]>=.7 and (len(scores)==1 or scores[0][0]-scores[1][0]>=.1):
            candidates[fid]=scores[0]
    reused=Counter(i for _,i in candidates.values())
    result=[]
    for fid,p,t in features:
        if fid in candidates:
            iou,i=candidates[fid]
            atlas_h=rows[i]["height"]
            if reused[i]==1 and 2<=atlas_h<=200:
                levels=buildings._meters(t["building:levels"])
                nominal=levels*3.2+(buildings._roof_rise(t) or 0)
                xy=buildings._lattice(p,max(.5,(p.area/1200)**.5))
                if len(xy):
                    top=buildings._fallback_top(p,xy,t,0,-.15,nominal)
                    # Align the footprint's mean plane elevation to the LoD1 estimate.
                    updated=nominal+weight*(atlas_h-top.mean())
                    if updated>max(1,buildings._roof_rise(t) or 0):
                        records[fid]=dict(nominal_peak_m=nominal,atlas_m=atlas_h,peak_m=updated,iou=iou)
                        t=t|{"height":str(updated)}
        result.append((fid,p,t))
    return result,scenery,sources|{"height_fusion":{"source":atlas["path"],"license":"CC BY-NC 4.0","weight":weight,"matches":records}}

if __name__=="__main__":
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--atlas-weight",type=float,choices=(.5,1.),required=True)
    parser.add_argument("--atlas-extract",type=Path,default=Path(".cache/global-building-atlas/berkeley.json"))
    opts,sys.argv[1:]=parser.parse_known_args()
    atlas_extract=opts.atlas_extract
    weight=opts.atlas_weight
    roof_planes.allow_irregular=True
    with patch.object(build,"load_map",load),patch.object(build,"build_building",roof_planes.generate):
        build.main()
