"""Compare two aerial surveys along the emitted rail axis and two parallel controls."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import shapely
from rail_contacts import inventory
from worldblox.grid import Grid

sys.path.append(str(Path(__file__).resolve().parents[1]/"return-roofs"))
from returns_fit import extract


def run(base,feature,output):
    manifest=json.loads((base/"manifest.json").read_bytes())
    _,posts=inventory(base)
    selected=[p for p in posts if p["feature"].id==feature]
    feature_line=selected[0]["feature"].centerline
    selected.sort(key=lambda p:feature_line.project(shapely.Point(p["center"])))
    centers=np.array([p["center"] for p in selected])
    heads=np.array([p["head"]-.007 for p in selected])
    line=shapely.LineString(centers)
    distance=shapely.line_locate_point(line,shapely.points(centers))
    direction=(centers[-1]-centers[0])/line.length
    if np.linalg.norm(direction)<.995 or np.min(np.diff(distance))<.25:
        raise ValueError("This survey comparison requires one straight rail")
    normal=direction[::-1]*[-1,1]
    report={}
    for dataset in ("CA_AlamedaCo_3_2021","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"):
        points=extract(Grid(manifest["bounds_wsen"]),line.buffer(.75),dataset,classes=(0,1,2,6,8))
        xy=points[:,:2]-centers[0]
        station,lateral=xy@direction,xy@normal
        residual=points[:,2]-np.interp(station,distance,heads)
        interior=(station>=0)&(station<=distance[-1])
        row={}
        for offset in (-.4,0,.4):
            window=interior&(abs(lateral-offset)<.1)&(abs(residual)<.40)
            near=window&(abs(residual)<.12)
            row[str(offset)]=dict(all_elevations=int((interior&(abs(lateral-offset)<.1)).sum()),within_40cm=int(window.sum()),within_12cm=int(near.sum()),
                                  occupied_half_meter_bins=len(np.unique(np.floor(station[near]/.5))),
                                  median_signed_error_m=float(np.median(residual[window])) if window.any() else None)
        report[dataset]=row
    output.write_text(json.dumps(dict(feature=feature,length_m=line.length,tags=selected[0]["feature"].tags,counts=report),indent=2)+"\n")
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("feature")
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.base,args.feature,args.output)
