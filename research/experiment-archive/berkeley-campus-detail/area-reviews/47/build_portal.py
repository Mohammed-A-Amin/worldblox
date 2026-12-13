"""Fit the observed Birge north entrance to the archived lobby aperture."""
import base64
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import shapely
from shapely import STRtree, box
import trimesh

from audit_native_walls import native_walls, read_manifest, streamed_values
from benchmark_native import geometry_columns, once, read
from build_pilot import package
from entry_observations import EDGE_ID, HERE, OBS, SOURCE
from facade_detail import cut_openings
from grade_ground_photo_facade import first_depth
from worldblox.architectural_facade import WallFrame, panel, returns
from worldblox.architectural_materials import metric_uv
from worldblox.export import write_json

ROOT = Path("build/berkeley-campus-detail")
BUILD = ROOT/"ground-photo-campus"
FEATURE = "w24024501"
HOST = "r02_c05_w24024501_0_0_0_building"
FRAME_DEPTH = -0.35


def raw(tris):
    vertices = np.asarray(tris).reshape(-1,3)
    return trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1,3), process=False)


def payload_geometry(place, select):
    manifest = json.loads(next(value for _,value in streamed_values(place,{"manifest"})))
    keys = {mesh["key"]:mesh for mesh in manifest["meshes"] if select(mesh["node"])}
    packets = {key:[] for key in keys}
    for (_,key,chunk),value in streamed_values(place,{"Geometry"},keys=keys):
        packets[key].append((chunk,value))
    triangles=defaultdict(list)
    for key,info in keys.items():
        blob=base64.b64decode("".join(value for _,value in sorted(packets[key])),validate=True)
        points=geometry_columns(info,blob)[0]
        triangles[info["node"]].append((points+info["center"])*manifest["metersPerStud"])
    return {name:raw(np.concatenate(parts)) for name,parts in triangles.items()}


def photo_panel(frame, original_sill_m, observations, origin):
    photo=np.asarray(observations["rectified_source"]["frame_corners_px"])
    data=np.asarray(observations["plan"]["aperture_mapped_station_depth_m"])
    first_s,last_s = sorted(data[1:3,0])
    width = last_s-first_s
    aspect=np.linalg.norm(photo[[3,2]]-photo[[0,1]],axis=1).mean()/np.linalg.norm(
        photo[[1,2]]-photo[[0,3]],axis=1
    ).mean()
    height=width*aspect
    sill = original_sill_m-origin[1]
    door = box(first_s,sill,last_s,sill+height)
    front = {role:[] for role in ("concrete","glass","metal")}
    front["concrete"].append(returns(frame,door.exterior.coords,0,FRAME_DEPTH,"concrete"))
    front["glass"].append(panel(frame,door,FRAME_DEPTH,"glass"))
    normalized=observations["rectified_source"]["normalized_observations"]
    def station(u): return last_s-width*u
    def elevation(v): return sill+height*(1-v)
    def vertical(u,bottom,top,t):
        x = station(u)
        front["metal"].append(panel(frame,box(x-t/2,elevation(bottom),x+t/2,elevation(top)),FRAME_DEPTH+.02,"metal"))
    def horizontal(v,left,right,t):
        y = elevation(v)
        front["metal"].append(panel(frame,box(station(right),y-t/2,station(left),y+t/2),FRAME_DEPTH+.026,"metal"))
    for obs in ("transom_mullion_left","transom_mullion_right"):
        u = float(np.mean(np.asarray(normalized[obs])[:,0]))
        vertical(u,.29,.025,.043)
    left=np.asarray(normalized["door_leaf_left"])
    right=np.asarray(normalized["door_leaf_right"])
    for u in (np.mean(left[[0,3],0]),np.mean(right[[0,3],0]),np.mean(right[[1,2],0])):
        vertical(u,.985,.29,.055)
    header_v=float(np.mean(np.asarray(normalized["header_center"])[:,1]))
    horizontal(header_v,.021,.98,.05)
    horizontal(.956,.02,.98,.07)
    horizontal(.662,.20,.813,.082)
    for u in (.017,.983):
        vertical(u,.985,.015,.065)
    horizontal(.017,.015,.985,.069)
    return door,{role:metric_uv(trimesh.util.concatenate(parts),role) for role,parts in front.items()},height


def sample_ground(ground,frame,stations):
    eyes=frame.position(np.c_[stations,np.full(len(stations),60.)],.18)
    headings=np.broadcast_to([0,-1,0],eyes.shape).copy()
    hits,which,_=ground.ray.intersects_location(eyes,headings,multiple_hits=False)
    result=np.full(len(stations),np.nan)
    result[which]=hits.reshape(-1,3)[:,1]
    return result


def main():
    obs=read(HERE/"north-entry-observations.json")
    edge=read(OBS)["features"][EDGE_ID]
    source=read_manifest(BUILD)
    origin=np.asarray(source["assembled_origin_east_up_south_m"])
    start=np.asarray(edge["start"])-origin[[0,2]]
    end=start + np.asarray(edge["axis"])*edge["length_m"]
    frame=WallFrame.from_edge(start,end)
    old=once(BUILD)
    payload=payload_geometry(old,lambda node: node=="Collision-"+HOST or (
        node.startswith(("r02_c05_","r02_c06_")) and any(layer in node for layer in ("_ground","_pavers_","_concrete_","_brick_"))
    ))
    uncut=payload["Collision-"+HOST]
    terrain=trimesh.util.concatenate([value for name,value in payload.items() if name != "Collision-"+HOST])
    sill=float(obs["survey"]["primary"]["ground_q10_med_q90_m"][1])
    opening,parts,height=photo_panel(frame,sill,obs,origin)
    cut,area=cut_openings(uncut,np.eye(4),[(frame,[opening],STRtree([opening]))])
    if abs(area-opening.area)>.02*opening.area:
        raise ValueError(f"The archived opening overlaps only {area:.2f}/{opening.area:.2f} m² of the native shell")
    stations=np.linspace(opening.bounds[0]+.1,opening.bounds[2]-.1,7)
    actual_ground=sample_ground(terrain,frame,stations)+origin[1]
    # Terrain may be offset from surveyed paving, so the local visual package
    # records the grade and does not assert a seamless walkable integration.
    scene=trimesh.Scene()
    scene.add_geometry(metric_uv(cut,"concrete"),node_name=HOST+"-wall-finish")
    for role,part in parts.items():
        scene.add_geometry(part,node_name=f"r02_c05_{FEATURE}_0_ground_photo_{role}")
    station=opening.centroid.x
    eye=frame.position([[station-1.2,sill-origin[1]+1.65]],5)[0]
    target=frame.position([[station,sill-origin[1]+1.53]],0)[0]
    view={"id":"Birge Hall north entrance","eye":(eye/.28).tolist(),"target":(target/.28).tolist(),"fov":41}
    with old.open("rb") as handle:
        digest=file_digest(handle,"sha256").hexdigest()
    candidate=package(scene,"Birge Hall north entrance - Plan and photo candidate",HERE,{},[],[view],digest,
                      collision_proxies={HOST:(np.eye(4),uncut)})
    probes=np.c_[np.linspace(opening.bounds[0]+.25,opening.bounds[2]-.25,5),
                 np.full(5,sill-origin[1]+1.5)]
    selected={}
    for label,place in (("before",old),("candidate",candidate)):
        buildings,_=native_walls(place,{FEATURE},origin,source["meters_per_stud"])
        face=buildings[FEATURE].apply_translation(-origin)
        selected[label]=first_depth(face,frame,probes).tolist()
    stop=np.asarray(selected["candidate"])
    if not np.all(abs(stop-FRAME_DEPTH)<.03):
        raise ValueError("Packed Birge door obstructed by the native shell")
    with SOURCE.open("rb") as stream:
        photo_hash=file_digest(stream,"sha256").hexdigest()
    write_json(HERE/"review.json",{
        "status":"standalone packed portal verified",
        "build_feature":FEATURE,"wall_registry_segment":EDGE_ID,
        "source_baseline_sha256":digest,
        "plan_url":"https://digicoll.lib.berkeley.edu/record/265181/files/berkeley_space_plan_v2_2.pdf#page=26",
        "photograph_url":"https://dac.berkeley.edu/wayfinding/campus-buildings/birge-hall",
        "photograph_derivative_sha256":photo_hash,
        "photograph_date":"2018-09-07 EXIF",
        "placement_evidence":obs["plan"],
        "primary_and_older_survey":obs["survey"],
        "aperture_edge_station_y_navd88_m":[opening.bounds[0],sill,opening.bounds[2],sill+height],
        "plan_and_photo_aspect_measured_width_m":opening.bounds[2]-opening.bounds[0],
        "photo_estimated_height_m":height,"assumed_native_proxy_recess_m":abs(FRAME_DEPTH),
        "support_cut_wall_m2":area,
        "first_packed_surface_offsets_m":selected,
        "native_terrain_apron_m":[float(value) if np.isfinite(value) else None for value in actual_ground],
        "local_artifact":str(candidate),
        "limits":[
            "The aperture position and historic width derive from the scaled plan and mapped corners.",
            "The 2018 image sets visible frame proportions and subdivisions; height is estimated with near-frontal rectification.",
            "The named plan and photographs confirm a north entrance underneath the breezeway. The trim-depth proxy is modeled.",
            "The collision proxy remains closed like the source shell. The test includes the photo-backed entrance only.",
            "The west window row and the partial window adjacent to the north entrance remain unmodeled.",
        ],
    })
    (HERE/"birge-entrance.glb").write_bytes(scene.export(file_type="glb"))
    write_json(HERE/"birge-entrance.json",view)
    print("opening",opening.bounds,"height",height,"area",area,"grade",actual_ground,"rays",selected)


if __name__=="__main__":
    main()
