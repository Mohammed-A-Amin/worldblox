"""Measure this stair transition using packed surfaces and cached survey returns."""
import json
from hashlib import file_digest
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.ops import substring
import trimesh

from benchmark_native import children_by_name, geometry_columns, once
from native_davis_west import payload, read_mesh_blob, read_payload
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

HERE=Path(__file__).resolve().parent
DETAIL=HERE.parents[1]
ARCHIVE=Path("build/campus-matched-terminal-risers")
AUDIT=Path("research/transfer/stair-surfaces/join-ground-audit.json")
SCREEN=Path("research/transfer/stair-surfaces/join-campus.json")
TILE="r02_c05"
JOIN="r02_c05_stair_join_w1099761041_pavers_0"
LABELS={"primary":"CA_AlamedaCo_3_2021","older":"USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"}
WALK_NAME=re.compile(r"_(ground|(pavers|asphalt|wood|gravel|concrete|brick|stone)_\d+)$")
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
NODE="r02_c05_w1099761041_surveyed_stair_approach"
sys.path.insert(0,str(Path("research/transfer/return-roofs").resolve()))
from returns_fit import extract


def json_read(p):
    return json.loads(Path(p).read_text())


def sha_file(path):
    with path.open("rb") as fp:
        return file_digest(fp,"sha256").hexdigest()


def source_data():
    manifest=json_read(ARCHIVE/"manifest.json")
    tile=next(t for t in manifest["tiles"] if t["id"]==TILE)
    source=ARCHIVE/"tiles"/(TILE+".glb")
    if sha_file(source)!=tile["sha256"]:
        raise ValueError("Archived Sather Tower stair approach mesh differs")
    grid=Grid(manifest["bounds_wsen"])
    _,scene,map_cache=load_map(grid,Path(".cache/osm"))
    assert json_read(ARCHIVE/"sources.json")["map"]["responses_sha256"]==map_cache["responses_sha256"]
    routes={f.id:f for f in scene.features}
    stair=routes["w24026041"]
    approach=routes["w1099761041"]
    ends=[r for r in json_read(SCREEN) if r["stair"]==stair.id and r["path"]==approach.id]
    assert len(ends)==1 and ends[0]["stair_end"]==-1 and ends[0]["path_end"]==0
    observed=next(r for r in json_read(AUDIT) if r["stair"]==stair.id and r["path"]==approach.id)
    assert observed["primary"]["path"]["height_m"]==98.25224664771268
    stair_start=stair.centerline.reverse()
    path=approach.centerline
    joint=np.asarray(path.coords[0])
    np.testing.assert_allclose(joint,np.asarray(stair_start.coords[0]),atol=1e-8,rtol=0)
    a=joint-np.asarray(stair_start.interpolate(.4).coords[0])
    b=np.asarray(path.interpolate(.4).coords[0])-joint
    d=a/np.linalg.norm(a)+b/np.linalg.norm(b)
    across=d[::-1]*[-1,1]/np.linalg.norm(d)
    assert abs(ends[0]["offset_m"]-.4)<1e-8
    length=min(3.5,path.length*.9)
    width=approach.geometry.area/path.length
    cursor=substring(path,0,min(2.5,path.length))
    clip=cursor.buffer(min(.60,.35*width),cap_style="flat")
    exterior=cursor.buffer(width*.70,cap_style="flat").difference(clip)
    points=HERE/"frozen-route-surveys.npz"
    if points.exists():
        with np.load(points) as saved:
            surveys={label:saved[label+"_route"] for label in LABELS}
            around={label:saved[label+"_shoulder"] for label in LABELS}
    else:
        surveys={key:extract(grid,clip,flight,classes=(2,))[:,:3] for key,flight in LABELS.items()}
        around={key:extract(grid,exterior,flight,classes=(2,))[:,:3] for key,flight in LABELS.items()}
        np.savez_compressed(points,**{key+"_route":val for key,val in surveys.items()},
                                  **{key+"_shoulder":val for key,val in around.items()})
    assert [len(surveys[key]) for key in LABELS]==[44,12]
    model=trimesh.load_scene(source,process=False)
    transform,key=model.graph[JOIN]
    feature=model.geometry[key].copy()
    feature.apply_transform(transform)
    feature.apply_translation(ORIGIN+tile["translation_in_assembled_m"])
    feature.merge_vertices(merge_tex=True,merge_norm=True)
    if not feature.is_volume:
        raise ValueError("Cached Sather Tower approach is not closed geometry")
    return dict(mesh=feature,source_hash=sha_file(source),stair=stair_start,path=path,
                joint=joint,across=across,width=width,app_length=length,
                footprint=approach.geometry,stair_footprint=stair.geometry,stair_width=stair.geometry.area/stair.centerline.length,points=surveys,exterior=around,archive_tile=str(source))


def load_native(place):
    root=ET.parse(place)
    nodes=payload(root.getroot())
    value,meta,*_=read_payload(nodes)
    refs=children_by_name(nodes["Geometry"])
    if meta["metersPerStud"]!=.28:
        raise ValueError("Sather Tower native scale differs")
    items={}
    for e in meta["meshes"]:
        n=e["node"]
        if n.startswith(TILE+"_") and e["walkable"] and (WALK_NAME.search(n) or n==NODE):
            blob=read_mesh_blob(refs[e["key"]],e["key"])
            xyz=geometry_columns(e,blob)[0].astype(float)
            coords=(xyz+e["center"])*.28+ORIGIN
            items[n,e["key"]]=(e,coords,blob)
    return root,nodes,value,meta,items


def nearby(ctx,items):
    joint=ctx["joint"]
    bucket=[]
    names={}
    for (node,key),(e,tri,_) in items.items():
        local=tri[:,:,[0,2]]-joint
        close=(local.min(axis=1)<=(5.,5.)).all(axis=1)&(local.max(axis=1)>=(-5.,-5.)).all(axis=1)
        if close.any() and node!=NODE:
            bucket.append(tri[close])
            names[key]=int(close.sum())
    selected=np.concatenate(bucket)
    model=trimesh.Trimesh(selected.reshape(-1,3),np.arange(selected.size//3).reshape(-1,3),process=False)
    return model,names


def lanes(ctx,ds):
    # Match the measured shared stair/path tangent on either side of the OSM join.
    pts=np.array([list((ctx["stair"] if d<0 else ctx["path"]).interpolate(abs(d)).coords)[0]
                  for d in ds])
    return pts[None,:,:]+np.asarray([-.4,0,.4])[:,None,None]*ctx["across"]


def compare(ctx,floor,candidate):
    def heights(xy):
        base=mesh_heights(floor,xy)
        return base if candidate is None else np.fmax(base,mesh_heights(candidate,xy))
    distances=np.r_[np.arange(-.45,-.04,.10), np.arange(.05,ctx["app_length"]+.50,.1)]
    positions=lanes(ctx,distances)
    prof=heights(positions.reshape(-1,2)).reshape(3,-1)
    if not np.isfinite(prof).all():
        raise ValueError("Sather stair or path has a missed top probe")
    output={"join_delta_m":np.diff(prof,axis=1)[:,4].tolist(),
            "maximum_adjacent_station_delta_m":float(np.max(abs(np.diff(prof,axis=1)))),
            "levels":prof.tolist(),"station_distances_m":distances.tolist(),
            "probes":{}}
    for family in ("points","exterior"):
        for name,pts in ctx[family].items():
            result=heights(pts[:,:2])
            if not np.isfinite(result).all():
                raise ValueError("Sather Tower local survey lost a surface hit")
            diff=abs(result-pts[:,2])
            output["probes"][name+"_"+family]={"n":len(pts),"mae_m":float(diff.mean()),
                                                "within_15cm":int((diff<.15).sum())}
    p=ctx["path"]
    ds=np.arange(.10,ctx["app_length"]-.1,.1)
    mid=shapely.get_coordinates(shapely.line_interpolate_point(p,ds))
    tangent=shapely.get_coordinates(shapely.line_interpolate_point(p,ds+.02))-shapely.get_coordinates(shapely.line_interpolate_point(p,ds-.02))
    width=ctx["width"]
    cross=tangent[:,::-1]*[-1,1]/np.linalg.norm(tangent,axis=1)[:,None]
    offsets=np.asarray([-.5*width-.04,-.5*width+.065,.5*width-.065,.5*width+.04])
    edges=heights((mid[:,None,:]+cross[:,None,:]*offsets[None,:,None]).reshape(-1,2)).reshape(-1,4)
    output["lateral_max_delta_m"]=float(np.nanmax(abs(edges[:,[0,3]]-edges[:,[1,2]])))
    return output


def latest():
    for label in ("ground-photo-campus-v14-verified",):
        p=DETAIL/label
        if p.exists():
            return once(p)
    raise FileNotFoundError("Sather Tower route needs the recent campus place")


if __name__=="__main__":
    place=Path(sys.argv[1]) if len(sys.argv)>1 else latest()
    ctx=source_data()
    *_,items=load_native(place)
    mesh,names=nearby(ctx,items)
    report=dict(native_source=str(place),native_sha=sha_file(place),
        raw_mesh_triangles=len(ctx["mesh"].faces),width_m=ctx["width"],length_m=ctx["app_length"],
        native_local_chunks=names,before=compare(ctx,mesh,None),with_raw=compare(ctx,mesh,ctx["mesh"]))
    (HERE/"sather-tower-before.json").write_text(json.dumps(report,indent=2)+"\n")
    for key in ("before","with_raw"):
        print(key,{k:v for k,v in report[key].items() if k not in ("levels","station_distances_m")})
