"""Test the tracked adapter and re-read its output against the frozen Valley patch."""
import json
from pathlib import Path

import numpy as np
import trimesh

from build_pilot import package
from grade_overlap import NATIVE, HERE, BASE
import inspect_archive as src
from inspect_archive import world_to_wall
from native_valley_portals import (HOST, archive_meshes, controls, replay_valley_north_portals,
                                  valley_portal_stock_ids, verify_native_valley_portals)


def main():
    src.NATIVE=NATIVE
    origin,scale,bodies,placed,_=src.native()
    artifact=BASE/"valley-north-portals-assembled.glb"
    frozen_map=NATIVE/"Rebuilt/geometry/sources.json"
    geometry_manifest=NATIVE/"Rebuilt/geometry/manifest.json"
    sources=json.loads(frozen_map.read_bytes())["map"]
    transform=trimesh.transformations.translation_matrix(-origin)@np.linalg.inv(world_to_wall())
    colliders={HOST:(np.eye(4),bodies.pop("Collision-"+HOST).apply_transform(transform))}
    scene=trimesh.Scene()
    for name,mesh in bodies.items():
        scene.add_geometry(mesh.copy().apply_transform(transform),node_name=name,geom_name=name)
    removed=valley_portal_stock_ids(placed,origin)
    assert len(removed)==8
    try:
        valley_portal_stock_ids([p for p in placed if p["id"] not in removed],origin)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted missing planned stock sashes")
    wrong=controls()
    wrong["asset_sha256"]="0"*64
    try:
        archive_meshes(artifact,wrong)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted an unreviewed GLB digest")
    remaining=[p for p in placed if p["id"] not in removed]
    try:
        replay_valley_north_portals(scene,remaining,origin,colliders,{"responses_sha256":{}},artifact,
                                   suppressed_stock=removed)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted the wrong OSM tile")
    protected=set(scene.graph.nodes_geometry)
    receipt=replay_valley_north_portals(scene,remaining,origin,colliders,sources,artifact,suppressed_stock=removed)
    assert protected <= set(scene.graph.nodes_geometry)
    out=HERE/"tracked-native-probe"/"Roblox Studio"
    out.mkdir(parents=True,exist_ok=True)
    place=package(scene,"Valley Photo Portal Production Probe",out,{},[],[dict(eye=[0,10,0],target=[0,0,0])],
                  "P195 frozen Valley portal subset",collision_proxies=colliders,overview_only=True)
    checked=verify_native_valley_portals(place,geometry_manifest,artifact)
    result={"replay":receipt,"serialized":checked,"negative_guards_passed":["stock sash count","GLB digest","map digest"]}
    (HERE/"tracked-validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
