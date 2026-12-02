"""Infer major bay dividers from nonoverlapping detections nested in a matched outer opening."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import box


def divisions(outer, proposals):
    opening = box(*outer)
    x0,y0,x1,y1 = outer
    width, height = x1-x0, y1-y0
    children = []
    for p in proposals:
        rect = box(*p["bounds"])
        l,b,r,t = rect.bounds
        if .12 < (r-l)/width < .68 and (t-b)/height > .75 and rect.intersection(opening).area > .90*rect.area:
            children.append(((l-x0)/width,(r-x0)/width))
    children.sort()
    if len(children) < 2 or abs(children[0][0]) > .12 or abs(children[-1][1]-1) > .12:
        return []
    seams = []
    for left,right in zip(children,children[1:]):
        gap = right[0]-left[1]
        if not -.05 <= gap <= .12:
            return []
        seams.append(float(np.mean([left[1],right[0]])))
    return seams


def cross_ratio(points):
    a,b,c,d = points
    return (c-a)*(d-b)/((c-b)*(d-a))


if __name__=="__main__":
    directory=Path(__file__).parent
    manual=json.loads((directory/"davis-photo-fit.json").read_bytes())
    groups=json.loads((directory/"davis-auto-grade.json").read_bytes())
    proposals=groups["davis-rectified-boxes"]["proposals"]
    raw=groups["davis-photo-boxes"]["proposals"]
    rows=[]
    for parent in proposals:
        outer=box(*parent["bounds"])
        if not any(outer.intersection(box(*r["bounds"])).area/outer.union(box(*r["bounds"])).area>.65 for r in raw):
            continue
        seams=divisions(parent["bounds"],proposals)
        if not seams:
            continue
        for item in manual["inferred_openings"]:
            host=box(*item["bounds"])
            if host.intersection(outer).area/host.union(outer).area <= .65:
                continue
            lo,_,hi,_=parent["bounds"]
            fractions=[(lo+s*(hi-lo)-host.bounds[0])/(host.bounds[2]-host.bounds[0]) for s in seams]
            if all(.05 < f < .95 for f in fractions):
                item["vertical_dividers"]=fractions
                rows.append(fractions)
    controls=json.loads((directory/"owner-bay-check.json").read_bytes())
    measured=cross_ratio(controls["divider_x_at_transom_px"])
    score=dict(observed_cross_ratio=measured, uniform_cross_ratio=cross_ratio([0,1/3,2/3,1]),
               generated_cross_ratios=[cross_ratio([0,*s,1]) for s in rows if len(s)==2])
    (directory/"bay-divider-grade.json").write_text(json.dumps(score,indent=2)+"\n")
    print(json.dumps(manual,indent=2))
