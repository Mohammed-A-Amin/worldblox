"""Validate the tracked production replay, not only the local prototype."""

import json
import numpy as np
import trimesh

from benchmark_native import load_place
from build_pilot import package
from inspect_evans import ARCHIVE, NATIVE, HERE, packed_native
from native_evans_photo_replay import HOST, WALL, COLLISION, ROOF, evans_photo_stock_ids, read_archive, replay_evans_photo_facades, verify_native_evans


def main():
    geometry_manifest = NATIVE/"Rebuilt/geometry/manifest.json"
    origin = np.asarray(json.loads(geometry_manifest.read_bytes())["assembled_origin_east_up_south_m"])
    map_src = json.loads((geometry_manifest.parent/"sources.json").read_bytes())["map"]
    raw, modules = packed_native(NATIVE)
    scene = trimesh.Scene()
    proxies = {HOST:(np.eye(4),raw[COLLISION].copy().apply_translation(-origin))}
    for key,mesh in raw.items():
        if key != COLLISION:
            scene.add_geometry(mesh.copy().apply_translation(-origin),geom_name=key,node_name=key)
    roof_vertices = scene.geometry[ROOF].vertices.copy()
    proxy_vertices = proxies[HOST][1].vertices.copy()
    try:
        replay_evans_photo_facades(scene,modules,origin,proxies,{HOST:"concrete"},{"responses_sha256":{}},ARCHIVE)
    except ValueError as error:
        assert "P516" in str(error)
    else:
        raise AssertionError("Wrong map was accepted")
    try:
        read_archive(ARCHIVE,{"archive_tile":"tiles/r01_c05.glb","archive_sha256":"0"*64})
    except ValueError as error:
        assert "frozen P214" in str(error)
    else:
        raise AssertionError("Wrong archive digest was accepted")
    removed = evans_photo_stock_ids(modules,origin)
    remaining = [module for module in modules if module["id"] not in removed]
    retained,receipt = replay_evans_photo_facades(scene,remaining,origin,proxies,{HOST:"concrete"},map_src,ARCHIVE,
                                                  already_suppressed=removed)
    assert retained == remaining
    assert len(modules)-len(retained)==183
    np.testing.assert_array_equal(scene.geometry[ROOF].vertices,roof_vertices)
    np.testing.assert_array_equal(proxies[HOST][1].vertices,proxy_vertices)
    out=HERE/"tracked-native-probe"/"Roblox Studio"
    out.mkdir(parents=True,exist_ok=True)
    path=package(scene,"Evans Photo Facade Production Probe",out,{},[],[dict(eye=[0,10,0],target=[0,0,0])],
                 "Evans production probe",collision_proxies=proxies,overview_only=True)
    result=verify_native_evans(path,geometry_manifest)
    evidence={"replay":receipt,"serialized":result,"wrong_map_rejected":True,"wrong_archive_rejected":True}
    (HERE/"tracked-validation.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(json.dumps(evidence,indent=2))


if __name__=="__main__":
    main()
