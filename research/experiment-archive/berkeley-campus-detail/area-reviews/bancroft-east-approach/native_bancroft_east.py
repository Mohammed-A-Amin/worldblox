"""Reconstruct the measured Bancroft Steps east upper approach and stair join."""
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
from check_bancroft_east import (ORIGIN,compare,load_native,nearby,sha_file,source_data)
from native_davis_west import read_mesh_blob
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_corners,pack_node,put_bytes

TARGET=132.46562964941953
ASPHALT="r04_c10_asphalt_0"
STAIR="r04_c10_concrete_900"
PAVING_NODE="r04_c10_bancroft_east_asphalt_9900"
TERRAIN_NODE="r04_c10_bancroft_east_approach_ground"
ASPHALT_SHA="3c9124d090f4531de8b743b8c60d68293f2174a62832f7db9c5e05af37570e07"
STAIR_SHA="7201392b8901006a61dd8876d27be0ba66fc9526d8a9d717c868b74db336257f"
SCALE=.28
LENGTH=4.4
WIDTH=1.83
END_GRADE=2.85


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
    lateral=cubic((WIDTH-abs(o))/.54)
    # The outer shoulder blends into the existing terrain at the stair mouth.
    near_join=1-cubic((abs(o)-.84)/.25)*(1-cubic(s/.68))
    w=longitudinal*lateral*near_join
    y=TARGET+s*.012832921866011678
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
            raise ValueError("Bancroft outline lacks native surface support")
        previous[missing]=np.nanmean(near,axis=1)
    high=survey_level(xy,previous,is_terrain)
    low=previous-.068
    edges=trimesh.geometry.faces_to_edges(faces)
    _,u,n=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    if any(n>2):
        raise ValueError("Bancroft layout contains overlapping facets")
    a,b=edges[u[n==1]].T
    k=len(xy)
    sides=np.vstack((np.c_[b,a,a+k],np.c_[b,a+k,b+k]))
    bodies=np.vstack((faces,faces[:,::-1]+k,sides))
    vertices=np.vstack([np.c_[world[:,0],h,world[:,1]] for h in (high,low)])
    mesh=trimesh.Trimesh(vertices,bodies,process=False)
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError("Bancroft repaired surface is not a closed volume")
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
        raise ValueError("Bancroft native donor has a nonplanar texture phase")
    return fit


def create(context,parts):
    origin,axes=pose(context)
    paving=next(v for v in parts.values() if v[0]["node"]==ASPHALT)
    stair=next(v for v in parts.values() if v[0]["node"]==STAIR)
    if sha256(paving[2]).hexdigest()!=ASPHALT_SHA or sha256(stair[2]).hexdigest()!=STAIR_SHA:
        raise ValueError("Bancroft surveyed native host no longer matches")
    terrain=[v for v in parts.values() if v[0]["node"]=="r04_c10_ground"]
    nearby_ground=[]
    for row,xyz,blob in terrain:
        loc=(xyz[:,:,[0,2]]-origin)@axes.T
        keep=(loc.min(axis=1)<=(LENGTH+1,WIDTH+1)).all(axis=1)&(loc.max(axis=1)>=(-1,-WIDTH-1)).all(axis=1)
        if keep.any():
            nearby_ground.append((row,xyz[keep],blob,keep))
    if not nearby_ground or len({json.dumps(v[0]["maps"],sort_keys=True) for v in nearby_ground})!=1:
        raise ValueError("Bancroft underlying ground surface or texture changes within the planned approach")
    ground=soup(np.concatenate([v[1] for v in nearby_ground]))
    packed_bytes=paving[2]
    cols=geometry_columns(paving[0],packed_bytes)
    cols[0]=paving[1]
    grade_fit=uv_plane(cols[0],cols[2])
    uv_raw=np.concatenate([geometry_columns(r,b)[2][k] for r,_,b,k in nearby_ground])
    ground_fit=uv_plane(np.concatenate([v[1] for v in nearby_ground]),uv_raw)
    asphalt=soup(cols[0])
    up=asphalt.triangles[asphalt.face_normals[:,1]>.2]
    projected=shapely.polygons((up[:,:,[0,2]]-origin)@axes.T)
    ground_poly=box(0,-WIDTH,LENGTH,WIDTH)
    asphalt_poly=shapely.union_all(projected,grid_size=1e-8).intersection(ground_poly)
    if asphalt_poly.is_empty or not 4.<asphalt_poly.area<=ground_poly.area:
        raise ValueError("Bancroft asphalt footprint cannot be reconciled")
    made=[(PAVING_NODE,area_mesh(asphalt_poly,origin,axes,asphalt,grade_fit,False),paving[0]["maps"]),
          (TERRAIN_NODE,area_mesh(ground_poly,origin,axes,ground,ground_fit,True),nearby_ground[0][0]["maps"])]
    original=stair[1]
    old_y=original[:,:,1]
    top=float(old_y.max())
    foot=131.33474521757756
    if abs(top-132.2528284800211)>1e-6:
        raise ValueError("Original Bancroft top tread differs")
    new_xyz=original.copy()
    new_xyz[:,:,1]+=(TARGET-top)*np.clip((old_y-foot)/(top-foot),0.,1.)
    return made,stair,new_xyz,float(TARGET-top)


def diag(value):
    return {k:v for k,v in value.items() if k not in ("levels","station_distances_m")}


def grade(ctx,source_items,published,changed):
    old,p=nearby(ctx,source_items)
    cur,q=nearby(ctx,published)
    before=compare(ctx,old,None)
    after=compare(ctx,cur,None)
    if (max(abs(np.asarray(after["join_delta_m"])))>.055 or after["lateral_max_delta_m"]>.095 or
        after["probes"]["primary_points"]["mae_m"]>.042 or after["probes"]["older_points"]["mae_m"]>.12 or
        after["probes"]["primary_exterior"]["mae_m"]>=.63*before["probes"]["primary_exterior"]["mae_m"] or
        after["maximum_adjacent_station_delta_m"]>.145):
        raise ValueError(f"Bancroft paired approach checks fail: {diag(after)}")
    old_stair=next(v[1] for v in source_items.values() if v[0]["node"]==STAIR)
    assert float(old_stair[:,:,1].min())==float(changed[:,:,1].min())
    return diag(before),diag(after)


def patch(source,destination):
    if source.resolve()==destination.resolve() or destination.exists():
        raise FileExistsError("Choose an unused Bancroft candidate destination")
    ctx=source_data()
    tree,nodes,manifest,meta,parts=load_native(source)
    if any(e["node"] in {PAVING_NODE,TERRAIN_NODE} for e in meta["meshes"]):
        raise ValueError("Bancroft paired approach is already installed")
    additions,(stair,old,raw),new,delta=create(ctx,parts)
    arrays=nodes["Geometry"]
    refs=children_by_name(arrays)
    fields=geometry_columns(stair,raw)
    fields[0]=(new-ORIGIN)/SCALE-stair["center"]
    encoded,counts=pack_corners([(entry,"<f4" if i<3 else "u1") for i,entry in enumerate(fields)])
    stair["counts"]=counts
    arrays.remove(refs[stair["key"]])
    put_bytes(arrays,stair["key"],encoded)
    summaries=[]
    for name,mesh,maps in additions:
        begin=len(meta["meshes"])
        variant=mesh.copy().apply_translation(-ORIGIN)
        pack_node(np.eye(4),variant,{},np.zeros(3),SCALE,arrays,nodes["Images"],meta,name,None)
        if len(meta["meshes"])!=begin+1:
            raise ValueError("Bancroft surface does not fit one native object")
        e=meta["meshes"][-1]
        e.update(maps=maps.copy(),walkable=True)
        meta["triangles"]+=len(mesh.faces)
        summaries.append({"node":name,"native_key":e["key"],"faces":len(mesh.faces)})
    meta["sources"].append({"variant":"East Bancroft Steps surveyed stair and upper landing",
                            "approach_control":"CA_AlamedaCo_3_2021","preserved_mapped_steps":11})
    manifest.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".bancroft-east-",suffix=".rbxlx",dir=destination.parent,delete=False) as temporary:
        pending=Path(temporary.name)
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        del tree,nodes,arrays,refs
        *_,stored=load_native(pending)
        actual=next(v[1] for v in stored.values() if v[0]["node"]==STAIR)
        np.testing.assert_allclose(actual,new,atol=.000014,rtol=0)
        for ref,(_,mesh,maps) in zip(summaries,additions,strict=True):
            e,tri,_=stored[ref["node"],ref["native_key"]]
            assert e["walkable"] and e["maps"]==maps
            np.testing.assert_allclose(tri,mesh.triangles,atol=.000014,rtol=0)
        before,after=grade(ctx,parts,stored,actual)
        os.link(pending,destination)
    finally:
        pending.unlink(missing_ok=True)
    return {"source":str(source),"output":str(destination),"new_sha":sha_file(destination),
            "original_stair_native_buffer":stair["key"],"new_approach_geometry":summaries,
            "upper_tread_raised_m":delta,"mapped_treads":11,"before":before,"after":after}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--receipt",type=Path,required=True)
    cfg=parser.parse_args()
    result=patch(cfg.source,cfg.output)
    cfg.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
