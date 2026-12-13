"""Read a measured Haviland concrete doorway from the current native package."""
import json
from hashlib import file_digest
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely import Point
import trimesh

from benchmark_native import children_by_name, geometry_columns, once
from native_davis_west import payload, read_mesh_blob, read_payload
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

HERE=Path(__file__).resolve().parent
DETAIL=HERE.parents[1]
OLD=Path("build/berkeley-three-landings")
TILE="r01_c03"
ENTRY=12752956755
PATHWAY="w1377291592"
FLOOR="r01_c03_concrete_3"
DOOR_NODE="r01_c03_w24025038_0_1_0_mapped_doors"
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
SCALE=.28
ROOT_DATA=Path("research/transfer/entrance-relief")
LI_DAR="CA_AlamedaCo_3_2021"
sys.path.insert(0,str(Path("research/transfer/return-roofs").resolve()))
from returns_fit import extract


def read(p):
    return json.loads(Path(p).read_text())


def sha_file(p):
    with Path(p).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def latest():
    for v in ("ground-photo-campus-v10-verified",".ground-photo-campus-v10-stage","ground-photo-campus-v9-verified"):
        p=DETAIL/v
        if p.exists():
            return once(p)
    raise FileNotFoundError("Missing final Berkeley native place")


def context():
    m=read(OLD/"manifest.json")
    grid=Grid(m["bounds_wsen"])
    _,sc,map_source=load_map(grid,Path(".cache/osm"))
    assert map_source["responses_sha256"]==read(OLD/"sources.json")["map"]["responses_sha256"]
    door=next(d for doors in sc.entrances.values() for d in doors if d.node==ENTRY)
    footpath=next(f for f in sc.features if f.id==PATHWAY)
    region=Point(door.origin).buffer(3)
    old_grade=next(z["threshold"] for z in read(ROOT_DATA/"low-paving-cli-contacts.json")["rows"] if z["node"]==ENTRY)
    fit=next(z["fit"] for z in read(ROOT_DATA/"landing-clearance.json") if z["node"]==ENTRY)
    points=extract(grid,region,LI_DAR,classes=(0,1,2,6),point_source_ids=True)
    dx=(points[:,:2]-door.origin)@door.axis
    dz=(points[:,:2]-door.origin)@door.normal
    points=points[(points[:,3]==points[:,4])&(abs(points[:,2]-old_grade)<.65)&
                  (abs(dx)<=door.width/2+.25)&(dz>=.05)&(dz<=1.55)&(points[:,5]==603)]
    if len(points)!=71:
        raise ValueError("Haviland frozen holdout differs")
    tile=next(t for t in m["tiles"] if t["id"]==TILE)
    glb=OLD/"tiles"/(TILE+".glb")
    if sha_file(glb)!=tile["sha256"]:
        raise ValueError("Haviland archive tile hash differs")
    asset=trimesh.load_scene(glb,process=False)
    archive={}
    pos=ORIGIN+tile["translation_in_assembled_m"]
    for key in asset.graph.nodes_geometry:
        if "_concrete_" in key:
            matrix,part=asset.graph[key]
            archive[key]=asset.geometry[part].copy().apply_transform(matrix).apply_translation(pos)
    return dict(door=door,path=footpath,fit=fit,points=points,archive=archive,archive_sha=tile["sha256"])


def load(path):
    tree=ET.parse(path)
    nodes=payload(tree.getroot())
    value,meta,*_=read_payload(nodes)
    refs=children_by_name(nodes["Geometry"])
    selected={}
    for row in meta["meshes"]:
        name=row["node"]
        if not name.startswith(TILE+"_") or not (row["walkable"] or name==DOOR_NODE):
            continue
        raw=read_mesh_blob(refs[row["key"]],row["key"])
        attrs=geometry_columns(row,raw)
        attrs[0]=(attrs[0].astype(float)+row["center"])*SCALE+ORIGIN
        selected[row["key"]]=(row,raw,attrs)
    assert meta["metersPerStud"]==SCALE
    return tree,nodes,value,meta,refs,selected


def soup(corners):
    pos=np.asarray(corners).reshape(-1,3)
    return trimesh.Trimesh(pos,np.arange(len(pos)).reshape(-1,3),process=False)


def shapes(ctx,meshes):
    active=[]
    concrete=None
    for name,_,attrs in meshes.values():
        node=name["node"]
        delta=attrs[0][:,:,[0,2]]-ctx["door"].origin
        hit=(delta.min(axis=1)<=(4.,4.)).all(axis=1)&(delta.max(axis=1)>=(-4.,-4.)).all(axis=1)
        if not hit.any():
            continue
        if node==FLOOR:
            concrete=soup(attrs[0][hit])
        elif name["walkable"]:
            active.append(attrs[0][hit])
    if concrete is None or not active:
        raise ValueError("Missing Haviland pavement or support")
    return concrete,soup(np.concatenate(active))


def measure(ctx,native,surfaces):
    d=ctx["door"]
    xy=ctx["points"][:,:2]
    current=mesh_heights(native,xy)
    old=np.full(len(xy),np.nan)
    archive={}
    for name,mesh in ctx["archive"].items():
        hit=mesh_heights(mesh,xy)
        if np.isfinite(hit).any():
            archive[name]=int(np.isfinite(hit).sum())
            old=np.fmax(old,hit)
    if np.sum(np.isfinite(old))!=58:
        raise ValueError("Archive Haviland 58-point coverage has drifted")
    floor=mesh_heights(surfaces,xy)
    def report(v):
        good=np.isfinite(v)
        return dict(hits=int(good.sum()),held_mae_m=float(np.nanmean(abs(v-ctx["points"][:,2]))),
                    max_other_surface_above_target_m=float(np.nanmax(floor-v)))
    tests=np.arange(.05,4,.05)
    lanes=d.origin+np.linspace(-.40,.40,5)[:,None,None]*d.axis+tests[None,:,None]*d.normal
    return dict(native=report(current),archive=report(old),archive_material_nodes=archive,
                concrete_against_other=np.c_[current[:5],floor[:5]].tolist(),
                terminal_native=np.round(mesh_heights(native,lanes.reshape(-1,2)).reshape(5,-1)[:,:5],5).tolist(),
                terminal_other=np.round(mesh_heights(surfaces,lanes.reshape(-1,2)).reshape(5,-1)[:,:5],5).tolist())


if __name__=="__main__":
    path=Path(sys.argv[1]) if len(sys.argv)>1 else latest()
    ctx=context()
    *_,meshes=load(path)
    ground,paving=shapes(ctx,meshes)
    summary=measure(ctx,ground,paving)
    print(summary)
    from hashlib import sha256
    door,d_blob,d_attrs=next(row for row in meshes.values() if row[0]["node"]==DOOR_NODE)
    paver,p_blob,p_attrs=next(row for row in meshes.values() if row[0]["node"]==FLOOR)
    d=ctx["door"]
    diff=d_attrs[0][:,:,[0,2]]-d.origin
    loc=np.stack((diff@d.axis,d_attrs[0][:,:,1],diff@d.normal),axis=-1)
    guard=(abs(loc[...,0])<.68)&(abs(loc[...,2])<.35)
    span=loc[guard]
    print("sill",span.min(axis=0).tolist(),span.max(axis=0).tolist(),len(span))
    summary.update(source=str(path),source_sha=sha_file(path),archive_sha=ctx["archive_sha"],
        door={"x_out_y_bounds":[span.min(axis=0).tolist(),span.max(axis=0).tolist()],
              "faces":door["faces"],"key":door["key"],"sha256":sha256(d_blob).hexdigest(),"center":door["center"],
              "archive_fit":ctx["fit"]},
        paving={"faces":paver["faces"],"key":paver["key"],"sha256":sha256(p_blob).hexdigest(),"center":paver["center"]},
        door_map={"latlon":Grid().lonlat(*d.origin),"axis":d.axis.tolist(),"normal":d.normal.tolist(),"origin":d.origin.tolist(),
                  "width":d.width,"length":ctx["path"].centerline.length})
    (HERE/"haviland-v10-fit.json").write_text(json.dumps(summary,indent=2)+"\n")
