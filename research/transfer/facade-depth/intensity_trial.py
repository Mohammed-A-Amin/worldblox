"""Check whether local lidar intensity contrast repeats on the same exported wall surface."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.stats import spearmanr
from trial import frame
from worldblox.experiment import mesh_heights


def cell_medians(x,y,v,pitch):
    key=np.column_stack((np.floor(x/pitch),np.floor(y/pitch))).astype(int)
    _,inverse=np.unique(key,axis=0,return_inverse=True)
    groups=np.split(np.argsort(inverse),np.cumsum(np.bincount(inverse))[:-1])
    return {tuple(key[g[0]]):float(np.median(v[g])) for g in groups if len(g)>=2}


def local_contrast(values):
    blocks={}
    for (x,y),value in values.items():
        blocks.setdefault((x//8,y//8),[]).append(value)
    centers={k:np.median(v) for k,v in blocks.items() if len(v)>=8}
    return {k:float(value-centers[k[0]//8,k[1]//8]) for k,value in values.items()
            if (k[0]//8,k[1]//8) in centers}


def score(a,b,shift=0):
    common=[(x,y) for x,y in a if (x+shift,y) in b]
    if len(common)<24:return {"cells":len(common)}
    left,right=np.array([(a[x,y],b[x+shift,y]) for x,y in common]).T
    if min(np.ptp(left),np.ptp(right))==0:return {"cells":len(common)}
    dark=left<np.quantile(left,.2)
    cutoff=np.quantile(right,.2)
    return dict(cells=len(common),rank_correlation=round(float(spearmanr(left,right).statistic),3),
                dark_repeat=round(float((right[dark]<cutoff).mean()),3) if dark.any() else None,
                dark_prevalence=round(float((right<cutoff).mean()),3))


def run(folder,prefix,feature,wall,low,high):
    manifest=json.loads((folder/"manifest.json").read_bytes())
    scene=trimesh.load_scene(folder/"campus.glb",process=False)
    node,=[n for n in scene.graph.nodes_geometry if "_"+feature+"_" in n and n.endswith("_building")]
    t,key=scene.graph[node];mesh=scene.geometry[key].copy()
    groups=[]
    for flight in (0,1):
        raw=np.load(f"{prefix}-{flight}-{wall}.npz")
        if flight==0:
            mesh.apply_transform(frame(raw)@trimesh.transformations.translation_matrix(manifest["assembled_origin_east_up_south_m"])@t)
        # Sample close to the current face to limit foreground and roof contamination.
        keep=(raw["z"]>=low)&(raw["z"]<=high)
        st,z,n,src,intensity=[raw[k][keep] for k in ("st","z","side","src","intensity")]
        predicted=np.concatenate([mesh_heights(mesh,np.column_stack((st[q],z[q]))) for q in
                                  np.array_split(np.arange(len(z)),1+len(z)//3000)])
        keep=abs(predicted-n)<.45
        for strip in np.unique(src[keep]):
            use=keep&(src==strip)
            if use.sum()<50:continue
            cells=cell_medians(st[use],z[use],np.log1p(intensity[use]),.5)
            groups.append((flight,int(strip),local_contrast(cells)))
    results=[]
    for i,(f,s,a) in enumerate(groups):
        for ff,ss,b in groups[i+1:]:
            results.append(dict(pair=[f,s,ff,ss],aligned=score(a,b),shift_1m=score(a,b,2),
                                shift_minus_1m=score(a,b,-2)))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("package",type=Path)
    p.add_argument("prefix")
    p.add_argument("feature")
    p.add_argument("wall",type=int)
    p.add_argument("low",type=float)
    p.add_argument("high",type=float)
    a=p.parse_args()
    print(json.dumps(run(a.package,a.prefix,a.feature,a.wall,a.low,a.high),indent=2))
