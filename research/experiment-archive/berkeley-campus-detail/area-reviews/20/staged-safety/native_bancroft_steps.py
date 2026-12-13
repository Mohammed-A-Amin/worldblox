"""Carve the bounded terrain cover over the frozen west Bancroft Steps."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely import Polygon, STRtree, box

from check_steps import (AXES, GROUND, LENGTH, ORIGO, ORIGIN, OUTER, PAVING,
                         SCALE, SCOPE, SPEC, TREAD, WIDTH, controls, grade,
                         near, packed, surf)
from benchmark_native import children_by_name
from worldblox.studio_preview import normalize, pack_corners, put_bytes

EDGES = np.array(SCOPE["tread_station_edges_m"])
LEVELS = np.array(SCOPE["tread_profile_m"])
FEATHER = SCOPE["inside_endpoint_feather_m"]
CLEARANCE = SCOPE["target_clearance_m"]
# A short continuous transition under each riser keeps the ground closed at the break.
RISER_UNDERCUT = .014
CURVE_S = np.r_[0, np.column_stack((EDGES[1:-1]-RISER_UNDERCUT, EDGES[1:-1])).ravel(), LENGTH]
CURVE_Y = np.repeat(LEVELS, 2)
BOUNDARY = box(0, -OUTER, LENGTH, OUTER)
S_KNOTS = np.unique(np.r_[CURVE_S, FEATHER*.5, FEATHER, LENGTH-FEATHER, LENGTH-FEATHER*.5])
W_KNOTS = np.array([-OUTER, -(OUTER+WIDTH)/2, -WIDTH, 0, WIDTH, (OUTER+WIDTH)/2, OUTER])
CELLS = STRtree([box(a,c,b,d) for a,b in zip(S_KNOTS,S_KNOTS[1:])
                 for c,d in zip(W_KNOTS,W_KNOTS[1:])])


def cap_height(local_xy, original):
    station, lateral = np.moveaxis(local_xy, -1, 0)
    blend = np.clip(np.minimum(station, LENGTH-station)/FEATHER, 0, 1)
    blend *= np.clip((OUTER-abs(lateral))/(OUTER-WIDTH), 0, 1)
    y = np.interp(station, CURVE_S, CURVE_Y)-CLEARANCE
    return original-blend*np.maximum(0,original-y)


def cut_face(columns, index, xy, signed_area):
    planar = Polygon(xy)
    if planar.intersection(BOUNDARY).area <= 1e-9:
        return None
    shapes = [planar.difference(BOUNDARY)]
    shapes.extend(planar.intersection(CELLS.geometries[i])
                  for i in CELLS.query(planar,predicate="intersects"))
    pieces = [piece for shape in shapes for piece in shapely.get_parts(shape)
              if piece.area>1e-10]
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(pieces))
    points = shapely.get_coordinates(triangles).reshape(-1,4,2)[:,:3]
    determinants = np.linalg.det(points[:,1:]-points[:,:1])
    points[determinants*signed_area<0] = points[determinants*signed_area<0,::-1]
    residual = abs(np.abs(determinants).sum()-abs(signed_area))*.5
    if residual>2e-8:
        raise ValueError("Retriangulation dropped ground support")
    exterior = points[np.abs(determinants)>1e-9]
    slopes = (exterior-xy[0])@np.linalg.inv(xy[1:]-xy[0])
    weights = np.concatenate((1-slopes.sum(axis=-1,keepdims=True),slopes),axis=-1)
    xyz, norms, uv = [weights@array[index] for array in columns]
    new_height = cap_height(exterior,xyz[:,:,1])
    changed = np.max(abs(xyz[:,:,1]-new_height),axis=1) > 1e-8
    xyz[:,:,1] = new_height
    if changed.any():
        poly = xyz[changed]
        face = normalize(np.cross(poly[:,1]-poly[:,0],poly[:,2]-poly[:,0]))
        norms[changed] = face[:,None,:]
    return xyz,norms,uv


def carve(columns):
    xyz = columns[0]
    planar = (xyz[:,:,[0,2]]-ORIGO)@AXES.T
    area = np.linalg.det(planar[:,1:]-planar[:,:1])
    # Upward winding and the expected top elevations isolate the existing walkable skin.
    relevant = near(xyz,0)&(area<-1e-8)&(xyz[:,:,1].min(axis=1)>115)
    replacements = {}
    for index in np.flatnonzero(relevant):
        updated = cut_face(columns,index,planar[index],area[index])
        if updated is not None:
            replacements[index] = updated
    if not replacements:
        return None,0
    retained = np.setdiff1d(np.arange(len(xyz)),list(replacements),assume_unique=True)
    result = [np.concatenate([source[retained],*(parts[i] for parts in replacements.values())])
              for i,source in enumerate(columns)]
    return result,len(replacements)


def package_patch(source,destination):
    if source.resolve()==destination.resolve() or destination.exists():
        raise FileExistsError("Choose an unused output for the staged steps")
    tree,nodes,manifest,meta,refs,targets=packed(source)
    frozen = SPEC["source_mesh_chunk_sha256"]
    for name in (TREAD,PAVING):
        hashes = {sha256(blob).hexdigest() for _,blob,_ in targets[name]}
        if len(hashes)!=1:
            raise ValueError(f"The source pavement geometry changed at {name}")
        # Native compiler can rename the concrete bucket after assembling nearby features.
        if name==PAVING and hashes!=set(frozen[name]):
            raise ValueError("Original asphalt context differs")
    before = grade(targets)
    if before["buried_count"]<150:
        raise ValueError("Current native output does not reproduce the severe Bancroft obstruction")
    original_recipes = [ET.tostring(item) for name,item in nodes.items() if name not in {"Geometry","manifest"}]
    changes = {}
    staged_ground=[]
    for entry,blob,columns in targets[GROUND]:
        key=entry["key"]
        replaced,count=carve(columns)
        if not count:
            staged_ground.append((entry,blob,columns))
            continue
        if sha256(blob).hexdigest() not in frozen[GROUND]:
            raise ValueError("Affected terrain data is outside the frozen area20 proof")
        if len(columns)!=3 or not entry["walkable"] or entry.get("collisionProxy"):
            raise ValueError("Unexpected native ground material or collision role")
        center = np.asarray(entry["center"])
        xyz, normals, uv = replaced
        pos = (xyz-ORIGIN)/SCALE-center
        if np.ptp(pos.reshape(-1,3),axis=0).max()>128.01 or len(xyz)>20_000:
            raise ValueError("Retriangulated ground exceeds its original native packing limits")
        buf,counts=pack_corners(((pos,"<f4"),(normals,"<f4"),(uv,"<f4")))
        meta["triangles"] += len(pos)-entry["faces"]
        entry.update(counts=counts,faces=len(pos))
        nodes["Geometry"].remove(refs[key])
        put_bytes(nodes["Geometry"],key,buf)
        staged_ground.append((entry,buf,replaced))
        changes[key]={"source_sha256":sha256(blob).hexdigest(),
                      "output_sha256":sha256(buf).hexdigest(),
                      "original_top_facets_retriangulated":count,
                      "centroid_studs":entry["center"],"packed_triangles":len(pos)}
    if not changes:
        raise ValueError("No bounded ground triangles were changed")
    updated_targets={**targets,GROUND:staged_ground}
    new=validate(before,updated_targets)

    meta["sources"].append({"variant":"West Bancroft Steps local ground relief",
        "scope":"w311861380 up-facing terrain within the area20 bed",
        "ground_recipe_sha256": sha256((Path(__file__).resolve().parent.parent/
                                         "bancroft-terrain-cut.json").read_bytes()).hexdigest()})
    manifest.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".bancroft-steps-",suffix=".rbxlx",
                            dir=destination.parent,delete=False) as temp:
        pending=Path(temp.name)
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        del tree,nodes,refs
        _, reopened, _, stored, _, actual = packed(pending)
        serialized=validate(before,actual)
        stored_recipes=[ET.tostring(item) for name,item in reopened.items() if name not in {"Geometry","manifest"}]
        if (stored_recipes!=original_recipes or stored["triangles"]!=meta["triangles"] or
            set(children_by_name(reopened["Geometry"]))!={part["key"] for part in meta["meshes"]}):
            raise ValueError("Packing changed a source, material, recipe or native mesh identifier")
        np.testing.assert_allclose(serialized["ground"],new["ground"],rtol=0,atol=2e-5)
        os.link(pending,destination)
    finally:
        pending.unlink(missing_ok=True)
    result = {"feature":"w311861380","changes":changes,
              "before":summary(before),"after":summary(serialized)}
    return result


def summary(result):
    return {k:v for k,v in result.items() if not isinstance(v,np.ndarray)}


def validate(before,targets):
    after=grade(targets)
    for key in ("control_terrain","control_walk"):
        if not np.isfinite(before[key]).all() or not np.isfinite(after[key]).all():
            raise ValueError("An adjacent Bancroft approach or shoulder misses ground support")
        error=float(np.max(abs(after[key]-before[key])))
        if error>.002:
            raise ValueError(f"Unchanged Bancroft approach controls moved by {error:.4f} m")
        after["largest_"+key+"_change_m"]=error
    cut=before["ground"]-after["ground"]
    after["maximum_ground_cut_m"]=float(cut.max())
    after["unmoved_approach_and_shoulder_probes"]=len(controls())
    if after["buried_count"] or cut.max()>.49 or cut.min()<-.0003:
        raise ValueError(f"Cut profile did not clear all Bancroft treads: {summary(after)}")
    return after


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--receipt",required=True,type=Path)
    args=parser.parse_args()
    report=package_patch(args.source,args.output)
    args.receipt.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
