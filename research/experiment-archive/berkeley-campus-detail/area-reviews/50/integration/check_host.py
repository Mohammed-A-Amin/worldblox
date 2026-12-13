"""Probe Campbell's v2 packed terrain, passing floor joins and host-volume support."""
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from benchmark_native import geometry_columns, load_place, once
from worldblox.architectural_facade import WallFrame
from worldblox.experiment import mesh_heights

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent
NATIVE=Path("build/berkeley-campus-detail/ground-photo-campus-v2")
HOST="r01_c06_w24024499.0_0_0_0_building"
WALL=HOST+"-wall-finish"
FRAME_START=np.array([853.4828641779997,255.3529140467279])
FRAME_ALONG=np.array([0.9570357500499572,-0.2899699521093791])
FRAME_OUT=np.array([-0.2899699521093791,-0.9570357500499572])
FRAME_LENGTH=28.784888173995558


def mesh_of(triangles):
    unique,inverse=np.unique(triangles.reshape(-1,3),axis=0,return_inverse=True)
    return trimesh.Trimesh(unique,inverse.reshape(-1,3),process=False)


def pose_for(origin):
    delta=np.asarray(origin)[[0,2]]-FRAME_START
    return np.array([[FRAME_ALONG[0],0,FRAME_ALONG[1],FRAME_ALONG@delta],[0,1,0,origin[1]],
                     [FRAME_OUT[0],0,FRAME_OUT[1],FRAME_OUT@delta],[0,0,0,1]])


def fixture():
    origin=np.array(json.loads((NATIVE/"Rebuilt/geometry/manifest.json").read_text())["assembled_origin_east_up_south_m"])
    payload,recipe,buffers,_,_=load_place(once(NATIVE))
    poses=pose_for(origin)
    placements=[item for item in recipe["modules"] if item["wall"]=="w24024499.0-0-2"]
    kit_names={f"Kit-{p['kit']}" for p in placements}
    all_parts={}
    walking=[]
    unchanged=[]
    full={}
    nearby=("r01_c05_","r01_c06_","r02_c05_","r02_c06_")
    for part in payload["meshes"]:
        name=part["node"]
        if name not in kit_names and HOST not in name and (
                not name.startswith(nearby) or not part.get("walkable") or "_building" in name):
            continue
        geometry=geometry_columns(part,buffers[part["key"]])[0]
        coords=(geometry+part["center"])*payload["metersPerStud"]
        body=mesh_of(coords)
        target=full if name in kit_names or HOST in name else all_parts
        target.setdefault(name,[]).append(body)
        if target is all_parts:
            body=body.copy().apply_transform(poses)
            verts=body.triangles
            xz=verts[:,:,[0,2]]
            select=((xz.max(axis=1)>[6,-3])&(xz.min(axis=1)<[28,4])).all(axis=1)
            if select.any():
                part_mesh=mesh_of(verts[select])
                walking.append(part_mesh)
                if name not in {"r01_c06_ground","r01_c06_concrete_2"}:
                    unchanged.append(part_mesh)
    support = {name:trimesh.util.concatenate(chunks) for name,chunks in all_parts.items()
               if name in {"r01_c06_ground","r01_c06_concrete_2"}}
    return origin,poses,{k:trimesh.util.concatenate(v) for k,v in full.items()},placements,trimesh.util.concatenate(walking),support,trimesh.util.concatenate(unchanged)


def patch_for(poses):
    scene=trimesh.load_scene(SOURCE/"campbell-north-patch.glb",process=False)
    patch={}
    for node in scene.graph.nodes_geometry:
        t,k=scene.graph[node]
        patch[node]=scene.geometry[k].copy().apply_transform(poses@t)
    return patch


def main():
    origin,poses,bodies,placements,walking,support,_=fixture()
    data=json.loads((SOURCE/"grade.json").read_text())
    lo,hi=data["span_m"]
    d_from,d_to=np.arange(-2.20,1.277,.034),np.arange(.12,1.32,.1)
    ss=np.arange(lo+.012,hi-.001,.062)
    inner=np.array([[s,d] for s in ss for d in d_from])
    prior=mesh_heights(walking,inner)
    patch=patch_for(poses)
    floor=mesh_heights(patch["gallery_floor"],inner)
    overlap=np.isfinite(floor)&np.isfinite(prior)
    conflict=prior[overlap]-floor[overlap]
    inside=inner[overlap]
    piers=np.asarray(data["pier_centers_m"])
    offsets=np.abs(inside[:,0,None]-piers).min(axis=1)
    on_route=offsets > .76
    pairs = {
        name: {"faces":len(obj.faces),"vol":float(obj.volume),"is_volume":bool(obj.is_volume),
               "is_watertight":bool(obj.is_watertight),"winding":bool(obj.is_winding_consistent)}
        for name,obj in support.items()
    }
    result={
        "interior_open_bay_intrusions_m":np.quantile(conflict[on_route],[0,.1,.5,.9,.95,.98,1]).tolist(),
        "support_meshes":pairs,
        "native_fixture":str(NATIVE),"origin":origin.tolist(),
        "phase":"before-contact-fix",
        "wall_bounds":bodies[WALL].copy().apply_transform(poses).bounds.tolist(),
        "collider_bounds":bodies["Collision-"+HOST].copy().apply_transform(poses).bounds.tolist(),
        "collider_closed":bool(bodies["Collision-"+HOST].is_volume),
        "total_gallery_floor_station_probes":int(np.isfinite(floor).sum()),
        "stock_walk_surface_intrusions_m":np.quantile(conflict,[0,.1,.5,.9,.95,.98,1]).tolist(),
        "stock_floor_max_location":inside[conflict.argmax()].tolist(),
        "stock_walk_surface_intrusions_over_2cm":int((conflict>.02).sum()),
        "stock_route_hits":int(np.isfinite(prior).sum()),
        "patch_file_sha256":hashlib.sha256((SOURCE/"campbell-north-patch.glb").read_bytes()).hexdigest(),
        "placement_count":len(placements),
    }
    (HERE/"host-and-floor.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
