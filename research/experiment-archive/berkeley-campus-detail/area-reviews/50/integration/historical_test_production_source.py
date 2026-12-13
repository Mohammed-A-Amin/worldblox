"""Check the tracked adapter against the source v2 packed native building and walkway."""
import json
import numpy as np
import trimesh
from trimesh.visual.texture import TextureVisuals
from trimesh.visual.material import PBRMaterial

from benchmark_native import load_place,geometry_columns
from build_pilot import package
from check_host import fixture, NATIVE, SOURCE, HERE, HOST, WALL, mesh_of
from native_campbell_colonnade import (SUPPORT, STOCK, STRUCTURE, campbell_colonnade_stock_ids,
                                       replay_campbell_colonnade, grade_geometry, archive_parts)
from worldblox.experiment import mesh_heights


def main():
    origin,pose,bodies,placed,baseline_walk,support,unchanged=fixture()
    asset=SOURCE/"campbell-north-patch.glb"
    geometry=NATIVE/"Rebuilt/geometry"
    frozen=json.loads((geometry/"sources.json").read_bytes())["map"]
    proxies={HOST:(np.eye(4),bodies["Collision-"+HOST])}
    kits={name[4:]:body for name,body in bodies.items() if name.startswith("Kit-")}
    old_shutters=campbell_colonnade_stock_ids(placed,origin,kits)
    filtered=[p for p in placed if p["id"] not in old_shutters]
    assert old_shutters==STOCK and len(placed)-len(filtered)==11
    scene=trimesh.Scene()
    for name,body in {**bodies,**support}.items():
        if name.startswith(("Kit-","Collision-")):
            continue
        if name in SUPPORT:
            uv=body.vertices[:,[0,2]]*.01
            body.visual=TextureVisuals(uv=uv,material=PBRMaterial())
        scene.add_geometry(body,node_name=name,geom_name=name)
    external="r01_c05_concrete_0"
    context=unchanged.copy().apply_transform(np.linalg.inv(pose))
    scene.add_geometry(context,node_name=external,geom_name=external)
    saved=context.vertices.copy()
    try:
        replay_campbell_colonnade(scene,filtered,origin,proxies,{"responses_sha256":{}},asset,suppressed_stock=old_shutters)
    except ValueError:
        pass
    else:
        raise AssertionError("The wrong frozen map was accepted")
    try:
        replay_campbell_colonnade(scene,placed,origin,proxies,frozen,asset,suppressed_stock=old_shutters)
    except ValueError:
        pass
    else:
        raise AssertionError("The unsuppressed legacy openings were accepted")
    result=replay_campbell_colonnade(scene,filtered,origin,proxies,frozen,asset,suppressed_stock=old_shutters)
    np.testing.assert_array_equal(scene.geometry[external].vertices,saved)
    out=HERE/"tracked-native-probe"/"Roblox Studio"
    out.mkdir(exist_ok=True,parents=True)
    place=package(scene,"Campbell North Colonnade Production Probe",out,kits,
                  filtered,[dict(eye=[0,10,0],target=[0,0,0])],"Campbell controlled exterior",
                  collision_proxies=proxies,walkable_nodes=result["walkable_nodes"],overview_only=True)
    payload,modules,blobs,_,_=load_place(place)
    visible={}
    for part in payload["meshes"]:
        name=part["node"]
        xyz=(geometry_columns(part,blobs[part["key"]])[0]+part["center"])*payload["metersPerStud"]
        mesh=mesh_of(xyz)
        if name.startswith("r01_c06_campbell_north_"):
            group=name.removeprefix("r01_c06_campbell_north_")
            assert part["walkable"]==(group in STRUCTURE)
        if (name in SUPPORT):
            assert part["walkable"] is False
        visible.setdefault(name,[]).append(mesh.apply_transform(pose))
    packed={key:trimesh.util.concatenate(values) for key,values in visible.items()}
    archive=archive_parts(asset)
    physical={name:packed[f"r01_c06_campbell_north_{name}"] for name in archive}
    hosts=[mesh for name,mesh in packed.items() if name.startswith("Collision-"+HOST)]
    terrain=[mesh for node,mesh in packed.items() if any(node.startswith("Collision-"+key) for key in SUPPORT)]
    native_walk=trimesh.util.concatenate([*terrain,physical["gallery_floor"],packed[external]])
    checked=grade_geometry(hosts,physical,baseline_walk,native_walk)
    assert not any(item["id"] in STOCK for item in modules["modules"])
    evidence={"replay":result,"packed_geometry_checks":checked,"kept_context_mesh_unchanged":True,
              "new_solid_parts":len(archive),"native_archive_triangle_count":sum(len(mesh.faces) for mesh in physical.values()),
              "original_visual_supports_use_separate_colliders":list(SUPPORT),
              "negative_checks":["wrong map digest","missing stock plan"]}
    (HERE/"tracked-validation.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(json.dumps(evidence,indent=2))


if __name__=="__main__":
    main()
