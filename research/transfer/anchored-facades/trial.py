"""Estimate a facade symmetry axis from pairs of visible openings and recover masked partners."""
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tokyo-openings"))
from evaluate import Opening, read, wall_groups
from transfer_rows import regional_projection, translate_rows, geometric_matches

def reflected(visible, minimum):
    result=[]
    for group in wall_groups(visible,use_source_walls=False):
        if len(group)<2*minimum:continue
        n=group[0].normal
        axis=np.array([-n[1],n[0]])
        centers=np.array([w.center for w in group])
        x=centers[:,:2]@axis
        z=centers[:,2]
        width=np.array([w.width for w in group])
        height=np.array([w.height for w in group])
        i,j=np.triu_indices(len(group),1)
        valid=((abs(z[i]-z[j])<=.22)&(abs(width[i]-width[j])<=.25)&
               (abs(height[i]-height[j])<=.25)&(abs(x[i]-x[j])>=1))
        i,j=i[valid],j[valid]
        if len(i)<minimum:continue
        mid=(x[i]+x[j])/2
        # Shifted bins keep a real axis near a quantization boundary eligible.
        best=None
        for shift in (0,.125):
            bins=np.floor((mid+shift)/.25).astype(int)
            for value in np.unique(bins):
                selected=np.where(bins==value)[0]
                # A single observed pane can support at most one pair for this axis.
                center=np.median(mid[selected])
                used=set(); pairs=[]
                for k in selected[np.argsort(abs(mid[selected]-center),kind="stable")]:
                    if i[k] in used or j[k] in used:continue
                    used.update((i[k],j[k]));pairs.append(k)
                if len(pairs)<minimum:continue
                center=np.median(mid[pairs])
                rank=(len(pairs),-abs(center-(min(x)+max(x))/2),-np.mean(abs(mid[pairs]-center)))
                if best is None or rank>best[0]:best=(rank,center)
        if best is None:continue
        tree=cKDTree(centers)
        for w,station in zip(group,x):
            target=2*best[1]-station
            if target<min(x)-.30 or target>max(x)+.30:continue
            point=w.center.copy()
            point[:2]+=axis*(target-station)
            if tree.query(point)[0]<=.45:continue
            if any(np.linalg.norm(o.center-point)<.35 for o in result):continue
            result.append(replace(w,center=point))
    return result

def mask(w, fraction):
    return int.from_bytes(sha256(w.id.encode()).digest()[:8],"big")/2**64 < fraction

def evaluate(data):
    summary={}
    for fraction in (.25,.50,.75,"stripe"):
        counts=defaultdict(lambda:[0,0,0])
        total=0
        for windows in data:
            if fraction=="stripe":
                xs=np.array([w.center[0] for w in windows])
                lo,hi=xs.min()+np.ptp(xs)*np.array([.35,.65])
                keep=[not lo<=w.center[0]<=hi for w in windows]
            else:
                keep=[mask(w,fraction) for w in windows]
            visible=[w for w,k in zip(windows,keep) if k]
            held=[w for w,k in zip(windows,keep) if not k]
            total+=len(held)
            estimate={"translated":translate_rows(visible)}
            for minimum in (2,3):
                estimate["reflected_"+str(minimum)]=[o.center for o in reflected(visible,minimum)]
            translations=estimate["translated"]
            tree=cKDTree(translations) if len(translations) else None
            estimate["agreement"]=[pt for pt in estimate["reflected_3"] if tree is not None and tree.query(pt)[0]<=.25]
            for name,points in estimate.items():
                if fraction=="stripe":
                    points=[pt for pt in points if lo<=pt[0]<=hi]
                distances=geometric_matches(points,held)
                counts[name][0]+=len(points)
                counts[name][1]+=len(distances)
                counts[name][2]+=int(bool(distances))
        summary[str(fraction)]=dict(hidden=total,methods={k:dict(proposed=v[0],matched=v[1],buildings_with_matches=v[2]) for k,v in counts.items()})
    return summary

if __name__=="__main__":
    cities=defaultdict(list);seen=set()
    for f in sorted(Path("build/tokyo-opening-audit").glob("*.gml")):
        records,_=read(f,regional_projection(f))
        for ident,ws in records.items():
            if ident not in seen:
                cities["Tokyo" if f.stem.startswith("533") else "Osaka"].append(ws)
                seen.add(ident)
    report={city:evaluate(data) for city,data in cities.items()}
    Path(__file__).with_name("results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
