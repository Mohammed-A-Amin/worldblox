"""Replay the measured Grinnell crossing into a new packed Berkeley place."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.stats import theilslopes
from shapely import Point
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from benchmark_native import geometry_columns, load_place
from fit_deck import frame, PID
from grade_native_crossings import local_meshes
from native_davis_west import payload, read_payload
from screen import BASE, FLIGHTS, HERE
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_node

ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
SCALE=.28


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def frozen_surveys():
    return [np.load(HERE/f"grinnell-{name}-all-classes.npz")["points"] for name in FLIGHTS]


def xyz_at(origin, axis, across, stations, lateral):
    p=origin+stations[:,None]*axis+np.broadcast_to(lateral,len(stations))[:,None]*across
    return p


def closed_floor(origin, axis, across, stations, left, right, levels, depth):
    low=xyz_at(origin,axis,across,stations,left)
    high=xyz_at(origin,axis,across,stations,right)
    edges=np.stack((low,high),axis=1)
    top=np.stack((edges[:,:,0],levels,edges[:,:,1]),axis=2).reshape(-1,3)
    bottom=top-np.array([0,depth,0])
    count=len(top)
    faces=[]
    for i in range(0,count-2,2):
        faces += [[i,i+1,i+2],[i+1,i+3,i+2]]
    faces=np.array(faces)
    perimeter=np.r_[np.arange(0,count,2),np.arange(count-1,0,-2)]
    panels=[]
    for a,b in zip(perimeter,np.roll(perimeter,-1),strict=True):
        panels.extend(([a,b,a+count],[b,b+count,a+count]))
    mesh=trimesh.Trimesh(np.vstack((top,bottom)),np.vstack((faces,faces[:,::-1]+count,panels)),process=False)
    mesh.fix_normals()
    if not mesh.is_watertight or not mesh.is_volume:
        raise ValueError("Invalid Grinnell span topology")
    mesh.visual=TextureVisuals(uv=np.column_stack(((mesh.vertices[:,[0,2]]-origin)@axis,
                                                  (mesh.vertices[:,[0,2]]-origin)@across)),
                               material=PBRMaterial(roughnessFactor=.90))
    return mesh


def fit_geometry(base_floor):
    grid,origin,length,axis,across=frame()
    primary,older=frozen_surveys()
    s,o,y,c=primary.T
    gate=(c==17)&(s>=6)&(s<=length)&(o>=-2.5)&(o<=.20)
    if gate.sum()<325:
        raise ValueError("Grinnell bridge no longer has sufficient classified deck controls")
    # Every other longitudinal bin is reserved from the fit.
    fit=gate & (np.floor(s).astype(int)%2==1)
    slope,d,_,_=theilslopes(y[fit],s[fit],method="joint")
    if not (.020<slope<.06 and 63.35<d<63.85):
        raise ValueError("The measured Grinnell grade falls outside the observed deck profile")
    west_gate=(c==1)&(s>=0)&(s<6)&(o>=-.65)&(o<=.30)&(y>=63.68)&(y<=63.91)
    west_fit=west_gate & (np.floor(s).astype(int)%2==1)
    west_start=np.median(y[west_fit]-.021*s[west_fit])
    if west_fit.sum()<40 or not 63.66<west_start<63.80:
        raise ValueError("Grinnell west deck limit exceeds the recorded timber grade")
    levels_at_knots=(west_start,6*slope+d,length*slope+d)
    z=lambda stations: np.interp(stations,[0,6,length],levels_at_knots)
    # The center of the surveyed platform sits slightly north of the mapped line.
    s0=np.array([0,1.25,3,5,7,9,11,13,length])
    west=np.array([-1.05,-1.35,-1.6,-1.9,-2.2,-2.25,-2.25,-2.05,-1.12])
    east=np.array([.85,.65,.48,.42,.42,.42,.42,.42,.85])
    deck=closed_floor(origin,axis,across,s0,west,east,np.repeat(z(s0)[:,None],2,axis=1),.23)
    west_s=np.array([-3.15,-2.,-.7,0.])
    east_s=np.array([length,length+.55,length+1.1,length+1.55])
    shoulders=[]
    for stations,sign,deck_left,deck_right in ((west_s,-1,west[0],east[0]),(east_s,1,west[-1],east[-1])):
        weight=np.linspace(0,1,len(stations)) if sign==-1 else np.linspace(1,0,len(stations))
        left=-.8*(1-weight)+deck_left*weight
        right=.8*(1-weight)+deck_right*weight
        xy=np.concatenate([xyz_at(origin,axis,across,stations,l)[:,None] for l in (left,right)],axis=1)
        measured=mesh_heights(base_floor,xy.reshape(-1,2)).reshape(-1,2)
        if not np.isfinite(measured).all():
            raise ValueError("No native ground at one of the bridge approach ties")
        levels=measured*(1-weight[:,None]) + z(stations)[:,None]*weight[:,None]
        levels[[0 if sign==-1 else -1]]+=.002
        depth=max(.15,float(np.max(levels-measured)+.075))
        shoulders.append(closed_floor(origin,axis,across,stations,left,right,levels,depth))
    held={"spatial_holdout_2021":primary[(gate&~fit)|(west_gate&~west_fit),:3]}
    old_s,old_o,old_y,_=older.T
    gate_old=(old_s>0)&(old_s<length)&(old_o>=np.interp(old_s,s0,west)+.12)&(
        old_o<=np.interp(old_s,s0,east)-.12)&(abs(old_y-z(old_s))<.23)
    held["independent_2018"]=older[gate_old,:3]
    if len(held["independent_2018"])<27 or len(np.unique(np.floor(old_s[gate_old])))<8:
        raise ValueError("Grinnell older survey cannot validate crossing grade across the span")
    details={"length_m":float(length),"deck_level_m":[float(z(0)),float(z(length))],
             "class_17_training_count":int(fit.sum()),"observed_slope":float(slope),
             "deck_width_range_m":list(map(float,np.quantile(east-west,[0,1]))),
             "approach_length_m":[3.15,1.55],"mapped_way":f"w{PID}"}
    return grid,origin,length,axis,across,deck,shoulders,held,details,(s0,(west+east)/2)


def error(measures, base, final, origin, axis, across):
    xy=origin+measures[:,0,None]*axis+measures[:,1,None]*across
    old=mesh_heights(base,xy)
    new=mesh_heights(final,xy)
    assert np.isfinite(old).all() and np.isfinite(new).all()
    return {"samples":len(xy),"before_mae_m":float(np.mean(abs(old-measures[:,2]))),
            "after_mae_m":float(np.mean(abs(new-measures[:,2])))}


def local_blockers(loaded,grid,xy):
    meta,_,blobs,_,_=loaded
    tile_keys=tuple(t.key+"_" for t in grid.tiles() if t.polygon.intersects(Point(xy.mean(axis=0)).buffer(22)))
    lo,hi=xy.min(axis=0)-1,xy.max(axis=0)+1
    def select(row,xyz):
        coords=xyz[:,:,[0,2]]
        inside=((coords.min(axis=1)<=hi)&(coords.max(axis=1)>=lo)).all(axis=1)
        return xyz[inside]
    collision=[]
    for row in meta["meshes"]:
        name=row["node"].removeprefix("Collision-")
        if not (name.startswith(tile_keys) and row.get("walkable") and
                (row.get("collisionProxy") or "_building" in name or "trunk" in name)):
            continue
        pts=(geometry_columns(row,blobs[row["key"]])[0].astype(float)+row["center"])*SCALE+ORIGIN
        candidate=select(row,pts)
        if len(candidate):
            collision.append(candidate)
    return np.concatenate(collision) if collision else np.empty((0,3,3))


def clearance(triangles,xy,floor):
    blocks=np.full(len(xy),np.inf)
    if not len(triangles):
        return blocks
    q=triangles[:,:,[0,2]]
    ab=q[:,1]-q[:,0]
    ac=q[:,2]-q[:,0]
    det=ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
    keep=abs(det)>1e-9
    q,ab,ac,det,y=q[keep],ab[keep],ac[keep],det[keep],triangles[keep,:,1]
    for i,(site,level) in enumerate(zip(xy,floor,strict=True)):
        ap=site-q[:,0]
        u=(ap[:,0]*ac[:,1]-ap[:,1]*ac[:,0])/det
        v=(ab[:,0]*ap[:,1]-ab[:,1]*ap[:,0])/det
        intersection=(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
        if intersection.any():
            candidates=(y[:,0]+u*(y[:,1]-y[:,0])+v*(y[:,2]-y[:,0])-level)[intersection]
            above=candidates[candidates>.05]
            if len(above):
                blocks[i]=above.min()
    return blocks


def native_scene_place(source,destination):
    if source.resolve()==destination.resolve() or destination.exists():
        raise FileExistsError("Choose an unused Grinnell destination")
    template=load_place(source)
    grid,origin,length,axis,across=frame()
    middle=origin+axis*length/2
    old=local_meshes(BASE,middle,length/2+10,packed=template)
    tile=next(t.key for t in grid.tiles() if t.polygon.covers(Point(middle)))
    grid,origin,length,axis,across,deck,shoulders,held,details,path_center=fit_geometry(old["walking"])
    tree=ET.parse(source)
    nodes=payload(tree.getroot())
    manifest,meta,*_=read_payload(nodes)
    stock_colors=np.tile(np.array([111,88,63,255],dtype="u1"),(len(deck.vertices),1))
    paving_colors=[np.tile(np.array([103,103,99,255],dtype="u1"),(len(part.vertices),1)) for part in shoulders]
    parts=[(tile+"_grinnell_w234529359_wood_9001",deck,stock_colors)]
    for i,(part,colors) in enumerate(zip(shoulders,paving_colors,strict=True)):
        parts.append((f"{tile}_grinnell_tie_asphalt_{9002+i}",part,colors))
    if any(r["node"] in {n for n,_,_ in parts} for r in meta["meshes"]):
        raise ValueError("Grinnell deck is already in the native place")
    shape_records=[]
    for name,body,colors in parts:
        variant=body.copy().apply_translation(-ORIGIN)
        before_count=len(meta["meshes"])
        pack_node(np.eye(4),variant,{"vertex_colors":colors},np.zeros(3),SCALE,nodes["Geometry"],nodes["Images"],meta,name,None)
        if len(meta["meshes"])!=before_count+1:
            raise ValueError("Grinnell mesh exceeds the direct native packer limits")
        row=meta["meshes"][-1]
        row["walkable"]=True
        meta["triangles"]+=len(body.faces)
        shape_records.append({"node":name,"key":row["key"],"triangles":len(body.faces)})
    meta["sources"].append({"variant":"Grinnell Pathway surveyed bridge deck and approach grade",
                            "reference":FLIGHTS[0],"way":f"w{PID}"})
    manifest.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".grinnell-",suffix=".rbxlx",dir=destination.parent,delete=False) as tmp:
        pending=Path(tmp.name)
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        del tree,nodes,meta,manifest
        packed=load_place(pending)
        for rec,(name,body,_) in zip(shape_records,parts,strict=True):
            baked=next(r for r in packed[0]["meshes"] if r["key"]==rec["key"])
            if not baked.get("walkable") or baked["node"]!=name:
                raise ValueError("Grinnell lost its walking role in the native package")
            verts=(geometry_columns(baked,packed[2][baked["key"]])[0]+baked["center"])*SCALE+ORIGIN
            np.testing.assert_allclose(verts,body.triangles,atol=.000007,rtol=0)
        actual=local_meshes(BASE,middle,length/2+10,packed=packed)
        grades={name:error(dat,old["walking"],actual["walking"],origin,axis,across) for name,dat in held.items()}
        if not all(g["after_mae_m"]<.15 and g["after_mae_m"]<g["before_mae_m"]*.55 for g in grades.values()):
            raise ValueError(f"Independent Grinnell grade did not improve {grades}")
        samples=np.linspace(-3.45,length+1.85,205)
        centers=np.interp(samples,*path_center)
        xy=np.vstack([xyz_at(origin,axis,across,samples,centers+lane) for lane in (-.55,0,.55)])
        floors=mesh_heights(actual["walking"],xy)
        if not np.isfinite(floors).all():
            raise ValueError("The serialized Grinnell approaches do not join")
        grades_m=np.max(abs(np.diff(floors.reshape(3,-1),axis=1)),axis=1)
        headroom=clearance(local_blockers(packed,grid,xy),xy,floors)
        if (grades_m>.085).any() or (headroom<2.15).any():
            raise ValueError(f"Native Grinnell walking envelope fails continuity: {grades_m} / {headroom.min()}")
        deck_s=np.linspace(3.5,11.2,77)
        core=xyz_at(origin,axis,across,deck_s,-.1)
        lowered=mesh_heights(old["ground"],core)
        restored=mesh_heights(actual["walking"],core)
        if not np.isfinite(lowered).all():
            raise ValueError("The source creek corridor was lost")
        inventory={"walking_probes":len(xy),"samples_max_adjacent_rise_m":grades_m.tolist(),
                   "collision_hits_below_2_15m":int((headroom<2.15).sum()),
                   "maximum_deck_raise_above_existing_creek_m":float(np.max(restored-lowered))}
        os.link(pending,destination)
    finally:
        pending.unlink(missing_ok=True)
    return {"source":str(source),"output":str(destination),"native_sha":digest(destination),
            "source_sha":digest(source),"added_meshes":shape_records,"fit":details,"grades":grades,**inventory,
            "limit":"Timber thickness is a construction proxy. Rail geometry is excluded pending an exact ground reference."}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--receipt",type=Path,required=True)
    args=cli.parse_args()
    result=native_scene_place(args.source,args.output)
    args.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
