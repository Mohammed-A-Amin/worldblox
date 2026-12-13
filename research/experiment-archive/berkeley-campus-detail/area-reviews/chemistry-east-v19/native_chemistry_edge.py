"""Preserve the surveyed apron connection between two packed Chemistry Plaza landings."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from shapely import LineString, Point, polygonize, union_all
import trimesh

from profile import (BASE,DONOR,FLIGHTS,HERE,ORIGIN,SCALE,TILE,geometry,create_mesh,original_floors,
                     read_surveys,route_data,lateral)
from benchmark_native import geometry_columns, load_place, once
from native_davis_west import payload, read_payload
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_node

NODE=TILE+"_chemistry_east_loop_concrete_2100"
WIDTH=1.12
WALL="Collision-r01_c06_w24024502_0_0_0_building"
STATIONS=np.array([0.,1.8,3.05,7.13,10.19,11.21,12.22,13.24,14.26,15.28,16.23,18.,19.36])
LEVELS=np.array([106.637,106.637,106.602,106.595,106.597,106.610,106.640,106.755,106.741,
                 106.699,106.643,106.637,106.637])


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def levels(reg):
    return np.interp(reg,STATIONS,LEVELS)


def probes(route,step=.10,lanes=(-.64,-.32,0.,.32,.64)):
    positions=np.linspace(0,route.length,int(route.length/step)+1)
    shift=np.interp(positions,[0.,2.65,3.32,15.22,16.2,route.length],[0,0,-.38,-.38,0,0])
    return positions,np.array([[p+(d+q)*rail for (p,rail),q in zip((lateral(route,s) for s in positions),shift,strict=True)]
                               for d in lanes])


def wall_exclusion(loaded):
    row=next(r for r in loaded[0]["meshes"] if r["node"]==WALL)
    tri=(geometry_columns(row,loaded[2][row["key"]])[0].astype(float)+row["center"])*SCALE+ORIGIN
    mesh=create_mesh(tri)
    blocks=[]
    for level in (106.53,106.79,107.8,108.88):
        blocks_at_y=trimesh.intersections.mesh_plane(mesh,[0,1,0],[0,level,0])
        segments=[LineString(t[:,[0,2]]) for t in blocks_at_y if np.linalg.norm(t[1]-t[0])>1e-5]
        closed=polygonize(list(union_all(segments,grid_size=.000005).geoms))
        if closed.is_empty or closed.area<25:
            raise ValueError("Cannot isolate the measured Latimer front at Chemistry Plaza")
        blocks.extend(closed.geoms)
    return union_all(blocks).buffer(.12)


def plate(route,wall):
    area=route.buffer(WIDTH,cap_style="flat",join_style="round").difference(wall).segmentize(.23)
    if area.geom_type!="Polygon" or area.area<27:
        raise ValueError("Latimer clips away the measured path or leaves a disconnected ribbon")
    from shapely import box, constrained_delaunay_triangles, get_coordinates, get_parts
    x0,z0,x1,z1=area.bounds
    xs=np.linspace(x0,x1,int((x1-x0)/.35)+2)
    zs=np.linspace(z0,z1,int((z1-z0)/.35)+2)
    cells=[box(a,c,b,d) for a,b in zip(xs,xs[1:]) for c,d in zip(zs,zs[1:])]
    intersections=[part for cell in cells for part in get_parts(cell.intersection(area))
                   if part.geom_type=="Polygon" and part.area>1e-10]
    if abs(sum(x.area for x in intersections)-area.area)>.002:
        raise ValueError("The Chemistry surface breaks at its profile partitions")
    polys=get_parts(constrained_delaunay_triangles(intersections))
    xy=get_coordinates(polys).reshape(-1,4,2)[:,:3]
    xy,ids=np.unique(np.round(xy.reshape(-1,2),8),axis=0,return_inverse=True)
    faces=ids.reshape(-1,3)
    stations=np.array([route.project(Point(coords)) for coords in xy])
    # On the existing terrace, seat the band a few millimeters below the retained upper finish.
    high=levels(stations)
    xyz=np.c_[xy[:,0],high,xy[:,1]]
    jj=np.linalg.det(xy[faces[:,1:]]-xy[faces[:,:1]])
    faces=faces[abs(jj)>1e-10]
    faces[jj[abs(jj)>1e-10]>0]=faces[jj[abs(jj)>1e-10]>0,::-1]
    edges=trimesh.geometry.faces_to_edges(faces)
    _,loc,count=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    a,b=edges[loc[count==1]].T
    n=len(xy)
    sides=np.vstack((np.c_[b,a,a+n],np.c_[b,a+n,b+n]))
    volume=trimesh.Trimesh(np.vstack((xyz,xyz-(0,.22,0))),np.vstack((faces,faces[:,::-1]+n,sides)),process=True)
    volume.fix_normals()
    if not volume.is_volume:
        raise ValueError("The Chemistry apron is not a watertight volume")
    if abs(float(area.area)-volume.volume/.22)>.025:
        raise ValueError("The packed volume does not cover the measured pavement footprint")
    return volume,area


def nearby_obstructions(loaded, xz):
    lo,hi=xz.min(axis=0)-.2,xz.max(axis=0)+.2
    names=[]
    solids=[]
    shells=[]
    for row in loaded[0]["meshes"]:
        name=row["node"].removeprefix("Collision-")
        if not name.startswith(("r01_c06_","r02_c06_","r01_c07_","r02_c07_")):
            continue
        if not (row.get("collisionProxy") or "building" in name or "trunk" in name):
            continue
        triangles=(geometry_columns(row,loaded[2][row["key"]])[0].astype(float)+row["center"])*SCALE+ORIGIN
        box=triangles[:,:,[0,2]]
        relevant=((box.min(axis=(0,1))<=hi)&(box.max(axis=(0,1))>=lo)).all()
        if not relevant:
            continue
        names.append(row["node"])
        if row.get("collisionProxy") or (row.get("walkable") and "building" in name):
            solid=create_mesh(triangles)
            solid.merge_vertices()
            if solid.is_watertight:
                solids.append((row["node"],solid))
        clipped=((box.min(axis=1)<=hi)&(box.max(axis=1)>=lo)).all(axis=1)
        if clipped.any():
            shells.append((row["node"],create_mesh(triangles[clipped])))
    return set(names),solids,shells


def clearance(loaded,xy,floor):
    registered,solid,shell=nearby_obstructions(loaded,xy)
    origins=np.c_[xy[:,0],floor+.045,xy[:,1]]
    aim=np.tile([0.,1.,0.],(len(xy),1))
    failed={}
    minimum=None
    for name,shape in solid:
        count=int(shape.contains(origins).sum())
        if count:
            failed[name]=count
    for name,shape in shell:
        points,indices,_=shape.ray.intersects_location(origins,aim,multiple_hits=True)
        if len(indices):
            height=points[:,1]-floor[indices]
            low=height.min()
            minimum=low if minimum is None else min(low,minimum)
            n=int((height<2.15).sum())
            if n:
                failed[name]=n
    return failed,minimum,sorted(registered)


def survey_grades(route,old,new):
    clouds=read_surveys()
    xy=probes(route,.44,(-.64,0.,.64))[1].reshape(-1,2)
    registered=[]
    for i, cloud in enumerate(clouds):
        tree=cKDTree(cloud[:,:2])
        actual=[]
        source=[]
        for p in xy:
            h=cloud[tree.query_ball_point(p,.29 if i==0 else .48),2]
            h=h[(h>106.40)&(h<106.84)]
            if len(h)>=(5 if i==0 else 1):
                actual.append(p);source.append(float(np.median(h)))
        test=np.asarray(actual)
        a=mesh_heights(old,test)
        b=mesh_heights(new,test)
        ok=np.isfinite(a)&np.isfinite(b)
        n1=np.isfinite(a).sum()
        n2=np.isfinite(b).sum()
        err1=float(np.mean(abs(a[ok]-np.asarray(source)[ok])))
        err2=float(np.mean(abs(b-np.asarray(source))))
        if n2!=len(test) or err2>.135 or err2>=.35*err1:
            raise ValueError(f"The {FLIGHTS[i]} Chemistry apron does not improve: {err1}, {err2}")
        registered.append({"flight":FLIGHTS[i],"controls":len(test),"before_surface_hits":int(n1),
                           "after_surface_hits":int(n2),"before_mae_m_on_common":err1,"after_mae_m":err2})
    return registered


def append_mesh(source,destination):
    if destination.exists() or destination.resolve()==source.resolve():
        raise ValueError("Supply a new standalone output")
    route,_=route_data()
    base=load_place(source)
    floor,area=plate(route,wall_exclusion(base))
    original,west=original_floors(geometry(source),route.buffer(4))
    stations,lane_probes=probes(route)
    xy=lane_probes.reshape(-1,2)
    west_y=mesh_heights(west,xy).reshape(lane_probes.shape[:2])
    if not np.isfinite(west_y[:,[0,-1]]).all() or np.max(abs(west_y[:,[0,-1]]-106.64))>1e-4:
        raise ValueError("The intended west terrace tie is absent or moved")
    donor=next(x for x in base[0]["meshes"] if x["node"]==DONOR)
    attributes=geometry_columns(donor,base[2][donor["key"]])
    if len(attributes)!=4 or donor["maps"]:
        raise ValueError("Chemistry paving finish does not match the installed terrace")
    chosen=np.asarray(np.median(attributes[3].reshape(-1,4),axis=0),dtype="u1")
    colors=np.tile(chosen,(len(floor.vertices),1))
    new=trimesh.util.concatenate([original,floor])
    grade=survey_grades(route,original,new)
    initial_floors=mesh_heights(new,xy)
    if not np.isfinite(initial_floors).all():
        raise ValueError("The proposed Chemistry path still loses a floor point")
    collisions,_,_=clearance(base,xy,initial_floors)
    if collisions:
        raise ValueError(f"Do not intersect the existing Chemistry collider: {collisions}")
    tree=ET.parse(source)
    nodes=payload(tree.getroot())
    manifest,meta,*_=read_payload(nodes)
    if any(r["node"]==NODE for r in meta["meshes"]):
        raise ValueError("Chemistry elevated loop already exists")
    before=len(meta["meshes"])
    pack_node(np.eye(4),floor,{"vertex_colors":colors},-ORIGIN,SCALE,nodes["Geometry"],nodes["Images"],meta,NODE,None)
    if len(meta["meshes"])!=before+1:
        raise ValueError("Chemistry connection exceeds a native mesh chunk")
    row=meta["meshes"][-1]
    row["walkable"]=True
    meta["triangles"]+=row["faces"]
    meta["sources"].append({"variant":"Surveyed Chemistry east-edge corridor",
                             "ways":["w430889522","w128463528"],"flights":list(FLIGHTS)})
    manifest.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".chemistry-east-",suffix=".rbxlx",dir=destination.parent,delete=False) as handle:
        pending=Path(handle.name)
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        del tree,nodes,manifest
        loaded=load_place(pending)
        if (base[0]["meshes"]!=loaded[0]["meshes"][:-1] or
            any(blob!=loaded[2][key] for key,blob in base[2].items()) or
            base[1]!=loaded[1] or base[3:]!=loaded[3:]):
            raise ValueError("Chemistry replay moved geometry or source outside the exact surface")
        baked=loaded[0]["meshes"][-1]
        coordinates=(geometry_columns(baked,loaded[2][baked["key"]])[0]+baked["center"])*SCALE+ORIGIN
        np.testing.assert_allclose(coordinates,floor.triangles,atol=.000012,rtol=0)
        measured=trimesh.util.concatenate([original,create_mesh(coordinates)])
        grade=survey_grades(route,original,measured)
        revised=mesh_heights(measured,xy)
        before_y=mesh_heights(original,xy)
        collisions,overhead,others=clearance(loaded,xy,revised)
        rises=abs(np.diff(revised.reshape(lane_probes.shape[:2]),axis=1))
        if not np.isfinite(revised).all() or rises.max()>.085 or collisions:
            raise ValueError(f"Packed Chemistry continuity violates the verified lane envelope: {rises.max()}, {collisions}")
        os.link(pending,destination)
    finally:
        pending.unlink(missing_ok=True)
    return {"source":str(source.resolve()),"source_sha":checksum(source),
            "output":str(destination.resolve()),"native_sha":checksum(destination),
            "native_node":NODE,"triangles_added":baked["faces"],"walkable_length_m":route.length,
            "maximum_surface_width_m":2*WIDTH,"volume_footprint_m2":area.area,"walkability_samples":len(xy),
            "before_probes_more_than_30cm_below_real_grade":int((before_y<106.34).sum()),
            "before_no_floor_probe":int((~np.isfinite(before_y)).sum()),"after_no_floor_probe":0,
            "maximum_sample_step_m":float(rises.max()),"nearby_shells":others,
            "headroom_min_m_if_hit":None if overhead is None else float(overhead),
            "collision_hits_below_2_15m":0,"fastened_to_existing_plaza_ends":2,"survey_grades":grade,
            "note":"The wider eastern approach is held. Slab thickness is estimated. The new floor footprint is clipped to the unchanged Latimer Hall collider, within the surveyed paving."}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=once(BASE))
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    report=append_mesh(args.source,args.output)
    (args.output.parent/"grade.json").write_text(json.dumps(report,indent=2)+"\n")
    spec={"baseline":report["source"],"patch":report["output"],"patch_sha256":report["native_sha"],
          "key":"chemistry-east-edge-connection","nodes":"^"+re.escape(NODE)+"$"}
    (args.output.parent/"merge-spec.json").write_text(json.dumps(spec,indent=2)+"\n")
    print(json.dumps(report,indent=2))
