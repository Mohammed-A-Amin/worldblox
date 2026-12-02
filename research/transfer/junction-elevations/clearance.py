"""Constrain local terrain posts under measured decks and test dry-surface exposure after packing."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import shapely
import trimesh
from scipy.optimize import linprog
from deck_exposure import connections,read_heights
from worldblox.terrain import TerrainFaces
from worldblox.export import write_json
from worldblox.verify import verify
from trial import RoofAssembly,digest


def clearance_field(xy,need,y,bounds):
    move=np.isfinite(need)&(need>0)
    q=xy[move];need=need[move]
    if not len(q):return np.zeros_like(y),0
    w,n,e,s=bounds
    nz,nx=y.shape;uv=(q-[w,n])/([e-w,s-n])*[nx-1,nz-1]
    ij=np.minimum(uv.astype(int),[nx-2,nz-2]);fx,fz=(uv-ij).T
    first=fx+fz<=1;aa=ij[:,1]*nx+ij[:,0]
    corners=np.c_[np.where(first,aa,aa+nx+1),aa+1,aa+nx]
    ww=np.c_[abs(1-fx-fz),np.where(first,fx,1-fz),np.where(first,fz,1-fx)]
    ids,ii=np.unique(corners,return_inverse=True)
    matrix=np.zeros((len(q),len(ids)));matrix[np.arange(len(q))[:,None],ii.reshape(corners.shape)]=ww
    border=np.isin(ids%nx,[0,nx-1])|np.isin(ids//nx,[0,nz-1])
    # Penalize the maximum movement as well as the total. Never move a seam post.
    A=np.vstack([np.c_[-matrix,np.zeros(len(q))],np.c_[np.eye(len(ids)),-np.ones(len(ids))]])
    rhs=np.r_[-need,np.zeros(len(ids))]
    result=linprog(np.r_[np.ones(len(ids)),2.],A_ub=A,b_ub=rhs,
                   bounds=[(0,0 if locked else 1.5) for locked in border]+[(0,1.5)],method="highs")
    if not result.success:raise ValueError(result.message)
    delta=np.zeros_like(y);delta.flat[ids]=-result.x[:-1]
    return delta,len(q)


def run(base,out,margin=.20,water_margin=None):
    _,net,_,_=connections(base,Path(".cache/osm"))
    m=json.loads((base/"manifest.json").read_bytes());o=np.array(m["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    rows=json.loads((base/"auto-bridge-grade.json").read_bytes())
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg"))
    raw=RoofAssembly((base/"campus.glb").read_bytes())
    receipts={}
    for t in m["tiles"]:
        w,n,e,s=t["bounds_east_south_m"];bounds=(w,n,e,s)
        shapes=[net[k].geometry for k,row in rows.items() if row["status"]=="packaged" and shapely.box(*bounds).covers(net[k].geometry)]
        if not shapes:continue
        p=shapely.union_all(shapes);a,b,c,d=p.bounds
        x,z=np.meshgrid(np.arange(a,c,.10),np.arange(b,d,.10));mask=shapely.contains_xy(p.buffer(-.02),x,z);xy=np.c_[x[mask],z[mask]]
        deck=read_heights(base,xy,{"wood"})
        y=np.load(base/"terrain"/(t["id"]+".npy"))
        solids={"ground","grass"}
        if water_margin is None:
            solids.add("water")
        landscape=read_heights(base,xy,solids)
        delta,count=clearance_field(xy,landscape-deck+margin,y,bounds)
        water_delta=delta
        water_count=count
        if water_margin is not None:
            water=read_heights(base,xy,{"water"})
            water_delta,water_count=clearance_field(xy,water-deck+water_margin,y,bounds)
        if not (count or water_count):continue
        nz,nx=y.shape
        def height(xy,field):
            uv=(xy-[w,n])/([e-w,s-n])*[nx-1,nz-1];uv=np.clip(uv,[0,0],[nx-1,nz-1])
            ij=np.minimum(uv.astype(int),[nx-2,nz-2]);i,j=ij.T;fx,fz=(uv-ij).T
            a,b,c,d=field[j,i],field[j,i+1],field[j+1,i],field[j+1,i+1]
            return np.where(fx+fz<=1,a+fx*(b-a)+fz*(c-a),d+(1-fx)*(c-d)+(1-fz)*(b-d))
        local=RoofAssembly((base/t["glb"]).read_bytes())
        for node in local.nodes:
            if not (node.endswith("_ground") or any("_"+mat+"_" in node for mat in ("water","grass"))):continue
            transform,g=scene.graph[node];mesh=scene.geometry[g].copy()
            local_xy=mesh.vertices[:,[0,2]]+transform[:3,3][[0,2]]+o[[0,2]]
            dy=height(local_xy,water_delta if "_water_" in node else delta)
            if not dy.any():continue
            mesh.vertices[:,1]+=dy
            for obj in (raw,local):
                prim,=obj.tree["meshes"][obj.nodes[node]["mesh"]]["primitives"]
                obj._append_vec3(prim,"POSITION",mesh.vertices)
                if "NORMAL" in prim["attributes"]:obj._append_vec3(prim,"NORMAL",mesh.vertex_normals)
        local.write(out/t["glb"]);t["sha256"]=digest(out/t["glb"])
        np.save(out/"terrain"/(t["id"]+".npy"),y+delta)
        receipts[t["id"]]=dict(posts=int((delta<0).sum()),max_cut_m=float(-delta.min()),constraint_samples=count,water_constraint_samples=water_count,water_max_cut_m=float(-water_delta.min()))
    raw.write(out/"campus.glb");m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    write_json(out/"manifest.json",m);src=json.loads((base/"sources.json").read_bytes())
    src["deck_clearance"]=dict(tiles=receipts,margin_m=margin,water_margin_m=water_margin,program=digest(Path(__file__)),base=digest(base/"campus.glb"))
    write_json(out/"sources.json",src);verify(out)
    print(receipts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","out"):p.add_argument(k,type=Path)
    p.add_argument("--margin",type=float,default=.20)
    p.add_argument("--water-margin",type=float,help="Fit a separate clearance field for the water mesh")
    run(**vars(p.parse_args()))
