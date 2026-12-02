"""Blind application of the Valley tread segmentation to straight mapped stairs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

from canopies import level_segments
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights

sys.path.append(str(Path(__file__).resolve().parents[1]/"world-feature-inventory"))
from waste_baskets import read_heights

LAYERS={"ground","grass","concrete","asphalt","brick","pavers","gravel","stone","wood"}


def counted_segments(values, count):
    """Minimize within-tread squared error for the mapped number of levels."""
    n=len(values)
    if n<2*count:
        return []
    sums=np.r_[0,np.cumsum(values-values[0])]
    squared=np.r_[0,np.cumsum((values-values[0])**2)]
    costs=np.full(n+1,np.inf)
    costs[0]=0
    parent=np.zeros((count+1,n+1),int)
    for k in range(1,count+1):
        updated=np.full(n+1,np.inf)
        for end in range(2*k,n-2*(count-k)+1):
            starts=np.arange(2*(k-1),end-1)
            variances=squared[end]-squared[starts]-(sums[end]-sums[starts])**2/(end-starts)
            losses=costs[starts]+variances
            best=np.argmin(losses)
            updated[end]=losses[best]
            parent[k,end]=starts[best]
        costs=updated
    end=n
    result=[]
    for k in range(count,0,-1):
        start=parent[k,end]
        result.append((start,end))
        end=start
    return result[::-1]


def fit(f, points, counted):
    a,b = np.array(f.centerline.coords)[[0,-1]]
    length=np.linalg.norm(b-a)
    if length < .99*f.centerline.length:
        return "curved centerline",None
    direction=(b-a)/length
    normal=direction[::-1]*[-1,1]
    station=(points[:,:2]-a)@direction
    bins=np.floor(station/(.075 if counted else .15))
    groups=[station[bins==i] for i in np.unique(bins)]
    loc=np.array([np.median(g) for g in groups])
    if len(loc)<4 or loc[0]>.35 or length-loc[-1]>.35 or np.max(np.diff(loc))>.35:
        return "incomplete profile",None
    heights=np.array([np.median(points[bins==i,2]) for i in np.unique(bins)])
    count=int(f.tags["step_count"])
    spans=counted_segments(heights,count+1) if counted else level_segments(heights)
    if len(spans)!=count+1:
        return "mapped rise count disagrees",None
    levels=np.array([np.median(heights[i:j]) for i,j in spans])
    rise=np.diff(levels)*(1 if f.tags["incline"]=="up" else -1)
    if not ((rise>=.075)&(rise<=.26)).all():
        return "unsupported rise",None
    cuts=np.r_[0,[(loc[i-1]+loc[i])/2 for i,_ in spans[1:]],length]
    width=f.geometry.area/f.centerline.length
    basis=np.eye(4)
    basis[[0,2],0]=direction
    basis[[0,2],2]=normal
    boxes=[]
    for lo,hi,top in zip(cuts[:-1],cuts[1:],levels,strict=True):
        box=trimesh.creation.box(extents=[hi-lo,.12,width])
        x,z=a+(lo+hi)/2*direction
        basis[:3,3]=[x,top-.06,z]
        box.apply_transform(basis)
        boxes.append(box)
    return "fit",(trimesh.util.concatenate(boxes),a,b,direction,normal,width,levels)


def run(base,cache,output,counted):
    grid=Grid(json.loads((base/"manifest.json").read_bytes())["bounds_wsen"])
    _,sc,_=load_map(grid,Path(".cache/osm"))
    flights={f.id:f for f in sc.features if f.kind=="steps"}
    outcomes=Counter()
    candidates={}
    ends=[]
    for path in sorted(cache.glob("*-primary.npy")):
        fid=path.name.split("-")[0]
        if fid not in flights:
            continue
        feature=flights[fid]
        if feature.tags.get("incline") not in ("up","down") or not feature.tags.get("step_count","").isdigit():
            continue
        reason,trial=fit(feature,np.load(path),counted)
        outcomes[reason]+=1
        if trial is not None:
            mesh,a,b,d,n,w,levels=trial
            ends.extend([p+n*w*side for p in (a-d*.08,b+d*.08) for side in (-.35,0,.35)])
            candidates[fid]=(mesh,levels)
    endpoints=read_heights(base,np.array(ends),LAYERS).reshape(-1,2,3)
    scene=trimesh.Scene()
    references=[]
    for (fid,(mesh,levels)),actual in zip(candidates.items(),endpoints,strict=True):
        if not np.isfinite(actual).all() or np.max(abs(actual-levels[[0,-1],None]))>.20:
            outcomes["approach mismatch"]+=1
            continue
        scene.add_geometry(mesh,node_name=fid,geom_name=fid)
        points=np.load(cache/(fid+"-reference.npy"))
        references.append((fid,points))
    output.mkdir(parents=True,exist_ok=True)
    scene.export(output/"candidate-stairs.glb")
    loaded=trimesh.load_scene(output/"candidate-stairs.glb",process=False)
    coords=np.concatenate([arr[:,:2] for _,arr in references])
    current=read_heights(base,coords,LAYERS)
    offset=0
    rows=[]
    for fid,arr in references:
        size=len(arr)
        control=current[offset:offset+size]
        offset+=size
        predicted=mesh_heights(loaded.geometry[loaded.graph[fid][1]],arr[:,:2])
        paired=np.isfinite(control)&np.isfinite(predicted)
        rows.append(dict(id=fid,reference_returns=size,paired=int(paired.sum()),
                         overlay_mae_m=float(np.mean(abs(np.fmax(control,predicted)[paired]-arr[paired,2]))) if paired.any() else None,
                         buried_over_5cm=int(np.sum((control-predicted)[paired]>.05)),
                         mae_m=[float(np.mean(abs(x[paired]-arr[paired,2]))) for x in (control,predicted)] if paired.any() else None))
    use=[r for r in rows if r["paired"]]
    scores=np.average([r["mae_m"] for r in use],weights=[r["paired"] for r in use],axis=0)
    report=dict(base=base.name,outcomes=dict(outcomes),retained=len(rows),graded=len(use),
                pairs=sum(r["paired"] for r in rows),mae_m=scores.tolist(),rows=rows)
    (output/"transfer.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:v for k,v in report.items() if k!="rows"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","cache","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--counted",action="store_true")
    args=p.parse_args()
    run(args.base,args.cache,args.output,args.counted)
