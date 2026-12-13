"""Compare cached Chemistry access contours to the exact V18 packed walkway and shells."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from benchmark_native import children_by_name, geometry_columns, once
from native_davis_west import payload, read_mesh_blob, read_payload
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

OUT=Path(__file__).resolve().parent
DETAIL=OUT.parents[1]
EXISTING=OUT.parent/"60"
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
sys.path.insert(0,str(EXISTING))
from chemistry_plaza_controls import scene_map,FLIGHTS,OSM

def geometry(place):
    tree=ET.parse(place)
    node=payload(tree.getroot())
    _,meta,*_=read_payload(node)
    refs=children_by_name(node["Geometry"])
    parts={}
    normalized=tuple(k+"_" for k in ("r01_c06","r01_c07","r02_c06","r02_c07"))
    for row in meta["meshes"]:
        n=row["node"].removeprefix("Collision-")
        if not row.get("walkable") or not n.startswith(normalized):
            continue
        b=read_mesh_blob(refs[row["key"]],row["key"])
        tri=(geometry_columns(row,b)[0].astype(float)+row["center"])*.28+ORIGIN
        parts.setdefault(row["node"],[]).append(tri)
    return {n:np.concatenate(v) for n,v in parts.items()}


def create_mesh(tri):
    flat=tri.reshape(-1,3)
    return trimesh.Trimesh(flat,np.arange(len(flat)).reshape(-1,3),process=False)


def audit():
    grid,deck,paths=scene_map()
    raw=json.loads((EXISTING/"chemistry-plaza-path-controls.json").read_text())
    source=once(DETAIL/"ground-photo-campus-v18-verified")
    parts=geometry(source)
    has=["_concrete_","_asphalt_","_pavers_","_stone_","_brick_","_wood_","_gravel_"]
    floors={n:v for n,v in parts.items() if "building" not in n and
            (any(h in n for h in has) or n.endswith("_ground") or "chemistry_v17_" in n)}
    block={n:v for n,v in parts.items() if n.startswith("Collision-") or "building" in n}
    bounds=np.array(deck.buffer(24).bounds).reshape(2,2)
    limits=lambda tri:((tri[:,:,[0,2]].min(axis=1)<=bounds[1])&
                       (tri[:,:,[0,2]].max(axis=1)>=bounds[0])).all(axis=1)
    surface=create_mesh(np.concatenate([tri[limits(tri)] for tri in floors.values()]))
    blocks={n:create_mesh(t[limits(t)]) for n,t in block.items() if limits(t).any()}
    tags={w["id"]:w.get("tags",{}) for w in json.loads(OSM.read_text())["elements"] if w["type"]=="way"}
    all_routes={}
    for pid,path in paths.items():
        rec=raw[FLIGHTS[0]][str(pid)]
        old=raw[FLIGHTS[1]][str(pid)]
        points=np.array([xy for _,xy,_ in rec])
        base=mesh_heights(surface,points)
        bobs={n:mesh_heights(block,points) for n,block in blocks.items()}
        y_bot={n:mesh_heights(trimesh.Trimesh(block.vertices,block.faces[:,::-1],process=False),points)
               for n,block in blocks.items()}
        expected=[]
        blocked=[]
        marks=[]
        for i,((station,_,primary),(_,_,hold)) in enumerate(zip(rec,old)):
            align=[(n+m,y,z) for n,y in primary for m,z in hold if abs(y-z)<.2]
            valid=[(val,y,z) for val,y,z in align if val>=5]
            candidates=valid or align
            if not candidates:
                expected.append(float("nan"))
                blocked.append([])
                continue
            _,y,z=max(candidates,key=lambda t:t[0])
            active=[n for n,h in bobs.items() if np.isfinite(h[i]) and np.isfinite(y_bot[n][i])
                    and h[i]>y+.08 and y_bot[n][i]<y+1.8]
            expected.append(y)
            blocked.append(active)
            marks.append([station,*points[i].tolist(),float(base[i]),y,z,active])
        residual=np.array(expected)-base
        candidate=np.array([not b for b in blocked])&np.isfinite(residual)
        gaps=np.flatnonzero(candidate&(abs(residual)>.100))
        pad=[]
        if len(gaps):
            groups=np.split(gaps,np.flatnonzero(np.diff(gaps)>1)+1)
            for g in groups:
                pad.append({"stations":[rec[g[0]][0],rec[g[-1]][0]],"n":len(g),"delta_m":np.round(residual[g],3).tolist()})
        all_routes[str(pid)]={"tags":tags[pid],"mapped_length_m":rec[-1][0],"primary_with_old_control":int(np.isfinite(expected).sum()),
             "blocked_controls":sum(bool(b) for b in blocked),"unblocked_different":pad,"source_controls":marks}
    (OUT/"v18-chemistry-access-screen.json").write_text(json.dumps(all_routes,indent=2,allow_nan=True)+"\n")
    print(json.dumps({key:{k:v for k,v in value.items() if k!="source_controls"} for key,value in all_routes.items()},indent=2))


if __name__=="__main__":
    audit()
