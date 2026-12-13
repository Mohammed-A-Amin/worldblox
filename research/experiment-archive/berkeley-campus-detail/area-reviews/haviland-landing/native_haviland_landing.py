"""Fit the Haviland north landing above its existing concrete support."""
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
from check_haviland import (DOOR_NODE, FLOOR, ORIGIN, SCALE, context, load, shapes,
                           sha_file, soup)
from native_davis_west import read_mesh_blob
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_corners, pack_node, put_bytes

NODE = "r01_c03_w24025038_north_surveyed_landing"
DOOR_SHA = "a761fc226bd30f452901b9998960540f4922debdeef38e96e702ddc9ea42ca7a"
PAVER_SHA = "23e157672385016fbf765ddcb9f0bb97cb5cb3566edbf30df034303d41b82fc2"
FRAME_FLOOR = 85.5728950881958
PAD = .725


def to_local(ctx,points):
    d=ctx["door"]
    return (points-d.origin)@np.array([d.axis,d.normal]).T


def to_world(ctx,points):
    d=ctx["door"]
    return points@np.array([d.axis,d.normal])+d.origin


def top_faces(mesh):
    tri=mesh.triangles
    return np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,1]>1e-9


def triangulate(area):
    st=np.unique(np.r_[np.linspace(-PAD-1,PAD+1,32),-PAD,PAD])
    out=np.unique(np.r_[np.linspace(-.01,2.55,26),0.,1.55])
    cells=[box(a,c,b,d) for a,b in zip(st,st[1:]) for c,d in zip(out,out[1:])]
    tree=STRtree(cells)
    parts=[]
    for i in tree.query(area,predicate="intersects"):
        parts.extend(p for p in shapely.get_parts(area.intersection(cells[i])) if p.area>1e-11)
    tri=shapely.get_parts(shapely.constrained_delaunay_triangles(parts))
    raw=shapely.get_coordinates(tri).reshape(-1,4,2)[:,:3]
    plan,idx=np.unique(np.round(raw.reshape(-1,2),8),axis=0,return_inverse=True)
    face=idx.reshape(-1,3)
    det=np.linalg.det(plan[face[:,1:]]-plan[face[:,:1]])
    face=face[np.abs(det)>1e-10]
    face[det[np.abs(det)>1e-10]>0]=face[det[np.abs(det)>1e-10]>0,::-1]
    return plan,face


def on_old_floor(native,xy):
    base=mesh_heights(native,xy)
    miss=np.flatnonzero(~np.isfinite(base))
    if len(miss):
        offsets=np.array([[x,y] for x in (-1,0,1) for y in (-1,0,1) if x or y])*.000025
        near=(xy[miss,None]+offsets).reshape(-1,2)
        trials=mesh_heights(native,near).reshape(-1,len(offsets))
        if not np.isfinite(trials).any(axis=1).all():
            raise ValueError("Haviland unbacked surface exceeds the packed-coordinate snap bound")
        base[miss]=np.nanmean(trials,axis=1)
    return base


def resurface(ctx,original,attrs):
    active=np.asarray(original.triangles)[top_faces(original)]
    poly=shapely.polygons(to_local(ctx,active[:,:,[0,2]]))
    footprint=shapely.union_all(poly,grid_size=1e-8)
    area=footprint.intersection(box(-PAD-1,-.01,PAD+1,2.55))
    if area.is_empty or not area.is_valid or not .4<area.area<9.:
        raise ValueError("Haviland supported concrete footprint changed")
    xy,faces=triangulate(area)
    world=to_world(ctx,xy)
    ground=on_old_floor(original,world)
    x,z=xy.T
    ob=np.maximum.reduce((abs(x)-PAD,np.zeros(len(x)),z-1.55))
    w=np.clip(1-ob,0,1)
    w=w*w*(3.-2.*w)
    # Feather into the actual outward pavement edge, where the connected route is lower.
    # The near wall stays aligned to the surveyed doorway.
    edge=footprint.boundary.intersection(box(-PAD-1.3,.64,PAD+1.3,2.63))
    clearance=shapely.distance(shapely.points(xy),edge)
    if edge.is_empty:
        raise ValueError("Haviland target lacks a measurable outward pavement edge")
    edge_weight=np.clip(clearance/.19,0.,1.)
    w*=edge_weight*edge_weight*(3.-2.*edge_weight)
    fit=ctx["fit"]
    desired=fit["sill_m"]+fit["side_slope"]*x+fit["out_slope"]*(z-.08)
    top=ground-.008+w*np.maximum(0.,desired-ground+.008)
    base=np.minimum(top,ground)-.043
    top_xyz=np.c_[world[:,0],top,world[:,1]]
    bottom_xyz=np.c_[world[:,0],base,world[:,1]]
    edges=trimesh.geometry.faces_to_edges(faces)
    _,keep,inc=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    if np.any(inc>2):
        raise ValueError("Haviland local top stitching overlaps or branches")
    a,b=edges[keep[inc==1]].T
    count=len(xy)
    sides=np.vstack((np.c_[b,a,a+count],np.c_[b,a+count,b+count]))
    combined=np.vstack((faces,faces[:,::-1]+count,sides))
    result=trimesh.Trimesh(np.vstack((top_xyz,bottom_xyz)),combined,process=False)
    result.fix_normals()
    if not result.is_volume:
        raise ValueError("Haviland resurface and its support must form a closed solid")
    baked=attrs[0]
    raw=baked[:,:,[0,2]].reshape(-1,2)
    part_near=np.linalg.norm(baked[:,0,:][:,[0,2]]-ctx["door"].origin,axis=1)<7.
    h=np.cross(baked[:,1]-baked[:,0],baked[:,2]-baked[:,0])[:,1]>1e-9
    cond=np.repeat(h&part_near,3)
    p=np.c_[raw,np.ones(len(raw))]
    material_uv=attrs[2].reshape(-1,2)
    u=np.linalg.lstsq(p[cond],material_uv[cond],rcond=None)[0]
    if abs(p[cond]@u-material_uv[cond]).max()>.00012:
        raise ValueError("Haviland concrete uses a non-planar native texture phase")
    uv=np.c_[result.vertices[:,[0,2]],np.ones(len(result.vertices))]@u
    uv[:,1]=1-uv[:,1]
    result.visual=TextureVisuals(uv=uv,material=PBRMaterial())
    return result,area


def fit_door(ctx,attrs):
    pos=attrs[0]
    local=to_local(ctx,pos[:,:,[0,2]])
    x,z=local.transpose(2,0,1)
    take=(abs(x)<.56)&(z>-.002)&(z<.162)&(pos[:,:,1]>85.57)&(pos[:,:,1]<87.745)
    if take.sum()!=144 or abs(pos[:,:,1][take].min()-FRAME_FLOOR)>1e-6:
        raise ValueError("Haviland matching entrance geometry moved or changed")
    result=[c.copy() for c in attrs]
    result[0][:,:,1][take]+=ctx["fit"]["sill_m"]-FRAME_FLOOR
    return result


def grade(ctx,original,other,patch=None):
    d=ctx["door"]
    locations=ctx["points"][:,:2]
    known=np.isfinite(mesh_heights(original,locations))
    if known.sum()!=58:
        raise ValueError("The Haviland held group differs from the frozen location")
    locations=locations[known]
    stations=np.arange(.05,2.81,.05)
    tracks=d.origin+np.array([-.40,-.2,0,.2,.4])[:,None,None]*d.axis+stations[None,:,None]*d.normal
    sample=np.vstack((locations,tracks.reshape(-1,2)))
    stored=mesh_heights(original,sample)
    surface=mesh_heights(other,sample)
    if patch is not None:
        stored=np.fmax(stored,mesh_heights(patch,sample))
    blended=np.fmax(surface,stored)
    core=blended[len(locations):].reshape(5,-1)
    samples=d.origin+.08*d.normal+np.linspace(-.40,.40,5)[:,None]*d.axis
    near=mesh_heights(original,samples)
    if patch is not None:
        near=np.fmax(near,mesh_heights(patch,samples))
    return {"held_points":len(locations),
            "held_mae_m":float(np.mean(abs(ctx["points"][known,2]-blended[:len(locations)]))),
            "nearest_concrete_m":near.tolist(),"paths":core}


def finish(before,after,new,old,ctx,mask):
    outer=np.arange(.05,2.81,.05)>=2.58
    observed_shift=np.nanmax(abs(before["paths"][:,outer]-after["paths"][:,outer]))
    regular_slope=np.max(abs(np.diff(after["paths"],axis=1)))
    original_slope=np.max(abs(np.diff(before["paths"],axis=1)))
    near=abs(np.asarray(after["nearest_concrete_m"])-ctx["fit"]["sill_m"]).max()
    dims=np.asarray(mask.bounds).reshape(2,2)
    p,q=np.meshgrid(np.arange(dims[0,0]+.04,dims[1,0],.06),np.arange(dims[0,1]+.04,dims[1,1],.06))
    xy=np.c_[p.ravel(),q.ravel()]
    probes=to_world(ctx,xy[shapely.contains_xy(mask,*xy.T)])
    upper=mesh_heights(new,probes)
    lower=mesh_heights(trimesh.Trimesh(new.vertices,new.faces[:,::-1],process=False),probes)
    support=mesh_heights(old,probes)
    if not np.isfinite([upper,lower,support]).all():
        raise ValueError("Haviland filled volume has an uncovered floor support location")
    margin=float(np.min(support-lower))
    if (not np.isfinite(regular_slope) or near>.011 or observed_shift>.00025 or
        regular_slope>original_slope+.001 or margin<.036 or
        after["held_mae_m"]>=.5*before["held_mae_m"]):
        raise ValueError(f"Haviland packed readback fails its grading: {near=}, {observed_shift=}, {regular_slope=}, {margin=}, {after['held_mae_m']=}")
    return dict(placed_sill_max_gap_m=float(near),outside_blend_max_change_m=float(observed_shift),
                max_5cm_adjacent_height_m=float(regular_slope),
                previous_max_5cm_adjacent_height_m=float(original_slope),supported_points=len(probes),
                minimum_original_floor_inside_new_slab_m=margin)


def main(source,destination):
    if source.resolve()==destination.resolve() or destination.exists():
        raise FileExistsError("Use an unused Haviland output path")
    ctx=context()
    tree,nodes,manifest,meta,refs,meshes=load(source)
    if any(m["node"]==NODE for m in meta["meshes"]):
        raise ValueError("Haviland landing already installed")
    door,d_raw,da=next(row for row in meshes.values() if row[0]["node"]==DOOR_NODE)
    floor,f_raw,fa=next(row for row in meshes.values() if row[0]["node"]==FLOOR)
    if sha256(d_raw).hexdigest()!=DOOR_SHA or sha256(f_raw).hexdigest()!=PAVER_SHA:
        raise ValueError("Haviland requires its exact surveyed native frame and concrete")
    original,other=shapes(ctx,meshes)
    prepared,mask=resurface(ctx,original,fa)
    fitted=fit_door(ctx,da)
    before=grade(ctx,original,other)
    if before["held_mae_m"]<.06 or not floor["walkable"] or door["walkable"]:
        raise ValueError("Haviland baseline does not reproduce the documented approach issue")
    field=fitted.copy()
    field[0]=(fitted[0]-ORIGIN)/SCALE-door["center"]
    changed,counts=pack_corners(tuple((x,"<f4" if i<3 else "u1") for i,x in enumerate(field)))
    door["counts"]=counts
    nodes["Geometry"].remove(refs[door["key"]])
    put_bytes(nodes["Geometry"],door["key"],changed)
    asset=prepared.copy().apply_translation(-ORIGIN)
    count=len(meta["meshes"])
    pack_node(np.eye(4),asset,{},np.zeros(3),SCALE,nodes["Geometry"],nodes["Images"],meta,NODE,None)
    if len(meta["meshes"])!=count+1:
        raise ValueError("Haviland closed patch requires one native mesh")
    added=meta["meshes"][-1]
    added["maps"]=floor["maps"].copy()
    added["walkable"]=True
    meta["triangles"]+=len(prepared.faces)
    meta["sources"].append({"variant":"Haviland north surveyed concrete and mapped sill",
                            "archive_tile_sha256":ctx["archive_sha"]})
    manifest.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".haviland-",suffix=".rbxlx",dir=destination.parent,delete=False) as f:
        pending=Path(f.name)
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        del tree,nodes,refs
        _,_,_,reopened,refs,placed=load(pending)
        pinned=next(row for row in reopened["meshes"] if row["node"]==NODE)
        packed=read_mesh_blob(refs[pinned["key"]],pinned["key"])
        columns=geometry_columns(pinned,packed)
        pos=(columns[0].astype(float)+pinned["center"])*SCALE+ORIGIN
        np.testing.assert_allclose(pos,prepared.triangles,rtol=0,atol=.000013)
        if not pinned["walkable"] or pinned["maps"]!=floor["maps"]:
            raise ValueError("Haviland packed surface lost its pavement material or walkability")
        read_door,read_raw,read_fields=placed[door["key"]]
        if read_door["walkable"] or sha256(read_raw).hexdigest()!=sha256(changed).hexdigest():
            raise ValueError("Haviland doorway readback changed its intended visual-only placement")
        np.testing.assert_allclose(read_fields[0],fitted[0],rtol=0,atol=.000013)
        native_patch=soup(pos)
        after=grade(ctx,original,other,native_patch)
        checks=finish(before,after,native_patch,original,ctx,mask)
        os.link(pending,destination)
    finally:
        pending.unlink(missing_ok=True)
    compact=lambda item:{k:v for k,v in item.items() if k!="paths"}
    return {"door":12752956755,"source":str(source),"output":str(destination),
            "source_sha":sha_file(source),"candidate_sha":sha_file(destination),
            "packed_landing":pinned["key"],"faces_added":len(prepared.faces),
            "changed_door":door["key"],"modeled_sill_adjustment_m":ctx["fit"]["sill_m"]-FRAME_FLOOR,
            "before":compact(before),"after":compact(after),"checks":checks}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--receipt",type=Path,required=True)
    cfg=parser.parse_args()
    result=main(cfg.source,cfg.output)
    cfg.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
