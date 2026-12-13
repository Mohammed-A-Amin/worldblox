from hashlib import file_digest
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely import Polygon
import trimesh

from benchmark_native import children_by_name, geometry_columns, once
from native_davis_west import payload, read_mesh_blob, read_payload
from worldblox.experiment import mesh_heights

HERE=Path(__file__).resolve().parent
AREA=HERE.parent
DETAIL=AREA.parents[1]
EVIDENCE=json.loads((AREA/"wheeler-landing-evidence.json").read_text())
ROOT=EVIDENCE["native_placement"]
ORIGIN=np.asarray(ROOT["origin_east_up_south_m"])
DOOR=np.asarray(ROOT["door_origin_east_south_m"])
WALL=np.asarray([ROOT["side_axis_east_south"],ROOT["out_axis_east_south"]])
SCAN=np.load(AREA/"wheeler-readback.npz")
BRICK="r03_c04_brick_2"
FEATURE="r03_c04_r7981332"
MAPPED=FEATURE+"_0_1_0_mapped_doors"
ARCH=FEATURE+"_landmark_arched_entrances"
TRIM=FEATURE+"_landmark_carved_trim"
WOOD=FEATURE+"_landmark_entrance_joinery"
SCALE=.28


def geo_summary(path):
    tree=ET.parse(path)
    nodes=payload(tree.getroot())
    value,meta,*_=read_payload(nodes)
    if meta["metersPerStud"]!=SCALE:
        raise ValueError("Unexpected Wheeler native scale")
    refs=children_by_name(nodes["Geometry"])
    geometries={}
    target={BRICK,MAPPED,ARCH,TRIM,WOOD}
    for e in meta["meshes"]:
        name=e["node"]
        if name not in target and not (name.startswith("r03_c04_") and e["walkable"]):
            continue
        blob=read_mesh_blob(refs[e["key"]],e["key"])
        columns=geometry_columns(e,blob)
        columns[0]=(columns[0].astype(float)+e["center"])*SCALE+ORIGIN
        geometries[e["key"]]=(e,blob,columns)
    return tree,nodes,value,meta,refs,geometries


def world_pose(pair):
    return np.asarray(pair)@WALL+DOOR


def wall_pose(xy):
    return (np.asarray(xy)-DOOR)@WALL.T


def combined(triangles):
    xyz=np.concatenate(triangles).reshape(-1,3)
    return trimesh.Trimesh(xyz,np.arange(len(xyz)).reshape(-1,3),process=False)


def silhouette(tri):
    p=shapely.polygons(tri[:,:,[0,2]])
    return shapely.union_all(p[shapely.is_valid(p)])


def archived_brick():
    file=Path(EVIDENCE["archive_tile_glb"])
    with file.open("rb") as fd:
        assert file_digest(fd,"sha256").hexdigest()==EVIDENCE["archive_tile_glb_sha256"]
    archived=trimesh.load_scene(file,process=False)
    tf,key=archived.graph[BRICK]
    mesh=archived.geometry[key].copy()
    mesh.apply_transform(tf)
    mesh.apply_translation(EVIDENCE["archive_tile_to_metric_translation_east_up_south_m"])
    return mesh


def stats(containers):
    group={}
    walk=[]
    for e,_,columns in containers.values():
        name=e["node"]
        xyz=columns[0]
        local=wall_pose(xyz[:,:,[0,2]])
        keep=((local.min(axis=1)<=(4.,8.))&(local.max(axis=1)>=(-4.,-1.))).all(axis=1)
        if name in (BRICK,MAPPED,ARCH,TRIM,WOOD):
            group.setdefault(name,[]).append(xyz[keep])
        elif e["walkable"]:
            walk.append(xyz[keep])
    return {k:combined(g) for k,g in group.items()},combined(walk)


def measure(path):
    _,_,_,_,_,geos=geo_summary(path)
    models,surfaces=stats(geos)
    mesh=models[BRICK]
    archive=archived_brick()
    survey=SCAN["survey"]
    observed=survey[survey[:,5]==603]
    xy=observed[:,:2]
    sample=np.asarray(SCAN["stations"]).reshape(-1,2)
    brink=[m for m in (mesh,archive)]
    serial={}
    for label,m in zip(("app","archive"),brink):
        heights=mesh_heights(m,xy)
        profile=mesh_heights(m,sample).reshape(3,-1)
        ground=mesh_heights(surfaces,sample).reshape(3,-1)
        serial[label]=dict(held_hit=int(np.isfinite(heights).sum()),mean_err_m=float(np.nanmean(abs(heights-observed[:,2]))),
                           near_row_m=profile[:,0].tolist(),max_obstacle_m=float(np.nanmax(ground-profile)),
                           profile=profile.tolist())
    original=mesh.triangles
    bounds={"native":silhouette(original).bounds,"archive":silhouette(archive.triangles).bounds}
    objects={}
    for label in (MAPPED,ARCH,TRIM,WOOD):
        xyz=models[label].vertices
        loc=np.column_stack((wall_pose(xyz[:,[0,2]]),xyz[:,1]))
        loc=loc[(abs(loc[:,0])<1.7)&(abs(loc[:,1])<.55)]
        if not len(loc):
            objects[label]={"ptd_count":0}
            continue
        objects[label]=dict(
            ptd_count=len(loc),
            local_x_out_y_range=np.round([loc.min(axis=0),loc.max(axis=0)],6).tolist(),
            lowest_height_levels_m=np.unique(np.round(loc[:,2],6))[:12].tolist(),
            lower_y_for_plane={f"{depth:.3f}":float(loc[np.isclose(loc[:,1],depth,atol=.002),2].min())
                               for depth in np.unique(np.round(loc[:,1],3))
                               if np.isclose(loc[:,1],depth,atol=.002).any()})
    report={"source":str(path),"proof":serial,"components":objects,
        "footprint_area_m2":{"native":silhouette(original).area,"archive":silhouette(archive.triangles).area,
            "symmetric_difference":silhouette(original).symmetric_difference(silhouette(archive.triangles)).area},
        "footprint_bounds":bounds,
        "stock_brick_faces":len(mesh.faces),"archived_brick_faces":len(archive.faces)}
    (HERE/"v8-wheeler-fit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({**report,"proof":{k:{f:d for f,d in v.items() if f!="profile"} for k,v in serial.items()}},indent=2))

if __name__=="__main__":
    place=Path(sys.argv[1]) if len(sys.argv)>1 else once(DETAIL/"ground-photo-campus-v8-verified")
    measure(place)
