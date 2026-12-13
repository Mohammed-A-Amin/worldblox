"""Measure the closed flight and both approach layers in the serialized candidate."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from benchmark_native import once
from check_bancroft_east import (ARCHIVE, DETAIL, Grid, LABELS, extract, json_read,
                                load_native, mesh_heights, nearby, source_data)
from native_bancroft_east import ASPHALT, PAVING_NODE, TERRAIN_NODE, pose, soup

OUT=Path(__file__).resolve().parent
source=once(DETAIL/"ground-photo-campus-v12-verified")
patched=OUT/"bancroft-east-candidate.rbxlx"
ctx=source_data()
*_,stock=load_native(source)
*_,proposed=load_native(patched)
before,_=nearby(ctx,stock)
after,_=nearby(ctx,proposed)
line=ctx["stair"]
region=line.buffer(.595,cap_style="flat")
grid=Grid(json_read(ARCHIVE/"manifest.json")["bounds_wsen"])
summary={}
for k,source in LABELS.items():
    returns=extract(grid,region,source,classes=(2,))[:,:3]
    errors=[]
    for mesh in (before,after):
        v=mesh_heights(mesh,returns[:,:2])
        assert np.isfinite(v).all()
        errors.append(float(np.mean(abs(v-returns[:,2]))))
    summary[k]={"replayed_class_2_returns":len(returns),"mae_m":errors}
if summary["older"]["mae_m"][0]<=summary["older"]["mae_m"][1]:
    raise ValueError(f"Older survey does not agree with adjusted stair: {summary}")
base={
    PAVING_NODE:soup(next(c for (node,key),(_,c,_) in stock.items() if node==ASPHALT)),
    TERRAIN_NODE:soup(np.concatenate([c for (node,key),(_,c,_) in stock.items() if node=="r04_c10_ground"])),
}
origin,axis=pose(ctx)
for (node,key),(_,raw,_) in proposed.items():
    if node not in base:
        continue
    high=soup(raw)
    low=trimesh.Trimesh(high.vertices,high.faces[:,::-1],process=False)
    cols=(raw[:,:,[0,2]]-origin)@axis.T
    span=np.array([cols.min(axis=(0,1)),cols.max(axis=(0,1))])
    x,z=np.meshgrid(np.arange(span[0,0]+.035,span[1,0],.06),
                    np.arange(span[0,1]+.031,span[1,1],.06))
    pts=np.c_[x.ravel(),z.ravel()]@axis+origin
    a=mesh_heights(high,pts)
    b=mesh_heights(low,pts)
    old=mesh_heights(base[node],pts)
    active=np.isfinite(a)
    assert active.any() and np.isfinite(b[active]).all() and np.isfinite(old[active]).all()
    margin=old[active]-b[active]
    assert margin.min()>.047
    summary[node]={"support_probes":int(active.sum()),"minimum_overlap_m":float(margin.min())}
(OUT/"stair-and-layer-support.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
