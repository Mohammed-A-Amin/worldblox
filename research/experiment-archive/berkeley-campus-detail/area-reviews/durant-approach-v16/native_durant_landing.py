"""Rebuild the Durant stair approach at the measured upper path height."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import shapely
from shapely import STRtree, box
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from benchmark_native import children_by_name, geometry_columns
from prepare import (ORIGIN,compare,load_native,nearby,sha_file,source_data)
from native_davis_west import read_mesh_blob
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_node

TARGET=84.325
CONCRETE="r03_c04_concrete_3"
PAVING_NODE="r03_c04_durant_approach_concrete_9900"
TERRAIN_NODE="r03_c04_durant_approach_ground"
PAVER_SHA="671ddf55c098b8786198db5d9c8118cf20af76314ad792d921e5c613f98c6c36"
SCALE=.28
LENGTH=2.22
WIDTH=1.35
END_GRADE=1.28


def pose(context):
    line=context["path"]
    origin=np.asarray(line.coords[0])
    axis=np.asarray(line.interpolate(.4).coords[0])-origin
    axis/=np.linalg.norm(axis)
    return origin,np.array([axis,axis[::-1]*[-1,1]])


def soup(faces):
    v=np.asarray(faces).reshape(-1,3)
    return trimesh.Trimesh(v,np.arange(len(v)).reshape(-1,3),process=False)


def cubic(t):
    x=np.clip(t,0.,1.)
    return x*x*(3-2*x)


def survey_level(plan,current,is_terrain):
    s,o=plan.T
    longitudinal=cubic((LENGTH-s)/(LENGTH-END_GRADE))
    lateral=cubic((WIDTH-abs(o))/.58)
    # The outer shoulder blends into the existing terrain at the stair mouth.
    near_join=1-cubic((abs(o)-.92)/.28)*(1-cubic(s/.68))
    w=longitudinal*lateral*near_join
    y=np.interp(s,[0.,.22,.48,.65,.86,1.30,1.85,2.22],
                   [TARGET,84.323,84.285,84.233,84.158,84.168,84.138,84.107])
    y-=.028 if is_terrain else 0.
    return current-.009+w*np.maximum(0,y-current+.009)


def area_mesh(area,origin,axes,original,uv,is_terrain):
    x=np.unique(np.r_[np.linspace(0,LENGTH,30),.68,END_GRADE])
    y=np.unique(np.r_[np.linspace(-WIDTH,WIDTH,24),-.84,.84])
    grid=STRtree([box(a,c,b,d) for a,b in zip(x,x[1:]) for c,d in zip(y,y[1:])])
    pieces=[]
    for i in grid.query(area,predicate="intersects"):
        pieces.extend(p for p in shapely.get_parts(area.intersection(grid.geometries[i])) if p.area>1e-9)
    triangles=shapely.get_parts(shapely.constrained_delaunay_triangles(pieces))
    raw=shapely.get_coordinates(triangles).reshape(-1,4,2)[:,:3]
    xy,ids=np.unique(np.round(raw.reshape(-1,2),8),axis=0,return_inverse=True)
    faces=ids.reshape(-1,3)
    det=np.linalg.det(xy[faces[:,1:]]-xy[faces[:,:1]])
    keep=abs(det)>1e-10
    faces=faces[keep]
    orientation=(det[keep]*np.linalg.det(axes))>0
    faces[orientation]=faces[orientation,::-1]
    world=xy@axes+origin
    previous=mesh_heights(original,world)
    missing=np.flatnonzero(~np.isfinite(previous))
    if len(missing):
        shifts=np.array([[a,b] for a in (-1,0,1) for b in (-1,0,1) if a or b])*.000024
        near=mesh_heights(original,(world[missing,None]+shifts).reshape(-1,2)).reshape(-1,len(shifts))
        if not np.isfinite(near).any(axis=1).all():
            raise ValueError("Durant outline lacks native surface support")
        previous[missing]=np.nanmean(near,axis=1)
    high=survey_level(xy,previous,is_terrain)
    # A continuous base seats the whole landing across discontinuities in the older surface.
    low=np.full(len(previous),previous.min()-.095)
    edges=trimesh.geometry.faces_to_edges(faces)
    _,u,n=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    if any(n>2):
        raise ValueError("Durant layout contains overlapping facets")
    a,b=edges[u[n==1]].T
    k=len(xy)
    sides=np.vstack((np.c_[b,a,a+k],np.c_[b,a+k,b+k]))
    bodies=np.vstack((faces,faces[:,::-1]+k,sides))
    vertices=np.vstack([np.c_[world[:,0],h,world[:,1]] for h in (high,low)])
    mesh=trimesh.Trimesh(vertices,bodies,process=False)
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError("Durant repaired surface is not a closed volume")
    coords=np.c_[vertices[:,[0,2]],np.ones(len(vertices))]@uv
    coords[:,1]=1-coords[:,1]
    mesh.visual=TextureVisuals(uv=coords,material=PBRMaterial())
    return mesh


def uv_plane(tri,attrs):
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    top=n[:,1]>1e-9
    xy=tri[top][:,:,[0,2]].reshape(-1,2)
    u=attrs[top].reshape(-1,2)
    p=np.c_[xy,np.ones(len(xy))]
    fit=np.linalg.lstsq(p,u,rcond=None)[0]
    if not len(p) or abs(p@fit-u).max()>.0002:
        raise ValueError("Durant native donor has a nonplanar texture phase")
    return fit


def generate(context,parts):
    origin,axes=pose(context)
    pavers=next(v for v in parts.values() if v[0]["node"]==CONCRETE)
    if sha256(pavers[2]).hexdigest()!=PAVER_SHA:
        raise ValueError("Durant surveyed native pavers differ")
    terrain=[v for v in parts.values() if v[0]["node"]=="r03_c04_ground"]
    local=[]
    for row,xyz,blob in terrain:
        xy=(xyz[:,:,[0,2]]-origin)@axes.T
        keep=(xy.min(axis=1)<=(LENGTH+1,WIDTH+1)).all(axis=1)&(xy.max(axis=1)>=(-1,-WIDTH-1)).all(axis=1)
        if keep.any():
            local.append((row,xyz[keep],blob,keep))
    if not local or len({json.dumps(row["maps"],sort_keys=True) for row,_,_,_ in local})!=1:
        raise ValueError("Durant ground surface or texture changes within the planned approach")
    ground=soup(np.concatenate([v[1] for v in local]))
    cols=geometry_columns(pavers[0],pavers[2])
    paving_fit=uv_plane(pavers[1],cols[2])
    ground_uv=np.concatenate([geometry_columns(r,b)[2][keep] for r,_,b,keep in local])
    ground_fit=uv_plane(np.concatenate([v[1] for v in local]),ground_uv)
    paving=soup(pavers[1])
    up=paving.triangles[paving.face_normals[:,1]>.2]
    projected=shapely.polygons((up[:,:,[0,2]]-origin)@axes.T)
    ground_poly=box(0,-WIDTH,LENGTH,WIDTH)
    paving_poly=shapely.union_all(projected,grid_size=1e-8).intersection(ground_poly)
    if paving_poly.is_empty or not 2.<paving_poly.area<=ground_poly.area:
        raise ValueError(f"Durant detected paved footprint differs: {paving_poly.area}")
    return [(PAVING_NODE,area_mesh(paving_poly,origin,axes,paving,paving_fit,False),pavers[0]["maps"]),
            (TERRAIN_NODE,area_mesh(ground_poly,origin,axes,ground,ground_fit,True),local[0][0]["maps"])]


def compact(spec):
    return {k:v for k,v in spec.items() if k not in ("levels","station_distances_m")}


def validate(ctx,before_parts,after_parts):
    stock,_=nearby(ctx,before_parts)
    rebuilt,_=nearby(ctx,after_parts)
    left=compare(ctx,stock,None)
    right=compare(ctx,rebuilt,None)
    old_values=np.asarray(left["levels"])
    updated=np.asarray(right["levels"])
    np.testing.assert_allclose(updated[:,:5],old_values[:,:5],rtol=0,atol=.00005)
    rise=np.array(right["join_delta_m"])
    if (not ((rise>-.086)&(rise<.015)).all() or
        right["lateral_max_delta_m"]>.090 or
        right["probes"]["primary_points"]["mae_m"]>=.82*left["probes"]["primary_points"]["mae_m"] or
        right["probes"]["older_points"]["mae_m"]>=left["probes"]["older_points"]["mae_m"] or
        right["probes"]["primary_exterior"]["mae_m"]>=.85*left["probes"]["primary_exterior"]["mae_m"]):
        raise ValueError(f"Durant packed route differs from the surveyed grade: {compact(right)}")
    return {"before":compact(left),"after":compact(right),"unchanged_stair_side_probes":15}


def patch(source,destination):
    if source.resolve()==destination.resolve() or destination.exists():
        raise FileExistsError("Choose an unused Durant output")
    context=source_data()
    tree,nodes,manifest,meta,original=load_native(source)
    if any(e["node"] in {PAVING_NODE,TERRAIN_NODE} for e in meta["meshes"]):
        raise ValueError("Durant measured approach already exists")
    parts=generate(context,original)
    arrays=nodes["Geometry"]
    records=[]
    for name,mesh,maps in parts:
        count=len(meta["meshes"])
        variant=mesh.copy().apply_translation(-ORIGIN)
        pack_node(np.eye(4),variant,{},np.zeros(3),SCALE,arrays,nodes["Images"],meta,name,None)
        if len(meta["meshes"])!=count+1:
            raise ValueError("Durant surface could not fit one native mesh")
        q=meta["meshes"][-1]
        q.update({"maps":maps.copy(),"walkable":True})
        meta["triangles"]+=len(mesh.faces)
        records.append({"node":name,"native_key":q["key"],"faces":len(mesh.faces)})
    meta["sources"].append({"variant":"Durant surveyed lower stair landing",
                            "reference":"CA_AlamedaCo_3_2021","stair_way":"w1365834913","paving_way":"w1365834914"})
    manifest.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".durant-landing-",suffix=".rbxlx",dir=destination.parent,delete=False) as tmp:
        pending=Path(tmp.name)
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        del tree,nodes,arrays
        _,packed,_,_,readback=load_native(pending)
        geometry=children_by_name(packed["Geometry"])
        for proof,(_,mesh,maps) in zip(records,parts,strict=True):
            e,actual,_=readback[proof["node"],proof["native_key"]]
            if e["maps"]!=maps or not e["walkable"]:
                raise ValueError("Durant surface lost the original texture or walking role")
            np.testing.assert_allclose(actual,mesh.triangles,rtol=0,atol=.000013)
        check=validate(context,original,readback)
        os.link(pending,destination)
    finally:
        pending.unlink(missing_ok=True)
    return {"source":str(source),"output":str(destination),"native_sha":sha_file(destination),
            "added_meshes":records,**check}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--receipt",type=Path,required=True)
    args=cli.parse_args()
    result=patch(args.source,args.output)
    args.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
