"""Verify Campbell Hall's actual packed campus geometry without Studio."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from benchmark_native import geometry_columns, load_place, once
from check_host import HOST, SOURCE, fixture, mesh_of, pose_for
from native_campbell_colonnade import NEARBY, STOCK, STRUCTURE, archive_parts, grade_geometry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    _,_,_,_,old_floor,_,_=fixture()
    origin=np.asarray(json.loads((args.directory/"Rebuilt/geometry/manifest.json").read_bytes())["assembled_origin_east_up_south_m"])
    pose=pose_for(origin)
    payload,recipe,blobs,_,_=load_place(once(args.directory))
    archived=archive_parts(SOURCE/"campbell-north-patch.glb")
    if any(p["id"] in STOCK for p in recipe["modules"]):
        raise ValueError("Parked generic shutters remain in the Campbell colonnade")
    new_groups={}
    host_groups={}
    floor=[]
    archives_prefix="r01_c06_campbell_north_"
    for part in payload["meshes"]:
        name=part["node"]
        route=name.removeprefix("Collision-")
        is_host=name.startswith("Collision-"+HOST)
        is_photo=name.startswith(archives_prefix)
        is_route=part.get("walkable") and (route.startswith(NEARBY) and "_building" not in route or is_photo)
        if not (is_host or is_photo or is_route):
            continue
        triangles=(geometry_columns(part,blobs[part["key"]])[0]+part["center"])*payload["metersPerStud"]
        group=name.removeprefix(archives_prefix)
        if is_photo:
            if part.get("walkable",False)!=(group in STRUCTURE):
                raise ValueError(f"Unexpected Campbell collision at {name}")
            new_groups.setdefault(group,[]).append(triangles)
        if is_host:
            host_groups.setdefault(name,[]).append(triangles)
        if is_route and (not is_photo or group=="gallery_floor"):
            local=mesh_of(triangles).apply_transform(pose).triangles
            xyz=local[:,:,[0,2]]
            near=((xyz.max(axis=1)>[6,-3])&(xyz.min(axis=1)<[28,4])).all(axis=1)
            if near.any():
                floor.append(mesh_of(local[near]))
    if set(new_groups)!=set(archived) or len(host_groups)!=5:
        raise ValueError("Incomplete Campbell source groups or closed native fragments")
    for group,parts in new_groups.items():
        observed=np.concatenate(parts)
        wanted=archived[group].triangles
        if observed.shape!=wanted.shape or abs(observed-wanted).max()>.00003:
            raise ValueError(f"Campbell photo solid {group} moved during native serialization")
    meshes={key:mesh_of(np.concatenate(tris)).apply_transform(pose) for key,tris in new_groups.items()}
    hosts=[mesh_of(np.concatenate(tris)).apply_transform(pose) for tris in host_groups.values()]
    grades=grade_geometry(hosts,meshes,old_floor,trimesh.util.concatenate(floor))
    metrics={"full_place":str(once(args.directory)),"geometry_checks":grades,"native_photo_groups":len(new_groups),
             "closed_host_sections":len(host_groups),"retired_generic_modules":len(STOCK)}
    args.receipt.write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
