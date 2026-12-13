"""Repack the guarded upper-only adapter over the v2 native Zellerbach host."""
import json
import numpy as np
import trimesh

from build_pilot import package
from check_clearance import NATIVE, HERE, HOST, decode
from native_zellerbach_front import (PARTS, UPPER_STOCK, replay_zellerbach_upper,
                                      verify_zellerbach_upper, zellerbach_upper_stock_ids)


def main():
    origin,pose,bodies,placements,_=decode()
    inverse=np.linalg.inv(pose)
    template={k.removeprefix("Kit-"):v for k,v in bodies.items() if k.startswith("Kit-")}
    original_stock=zellerbach_upper_stock_ids(placements,origin,template)
    kept=[part for part in placements if part["id"] not in original_stock]
    assert len(kept)==13
    colliders={HOST:(np.eye(4),bodies["Collision-"+HOST].copy().apply_transform(inverse))}
    scene=trimesh.Scene()
    for key,body in bodies.items():
        if key.startswith(("Collision-","Kit-")):
            continue
        scene.add_geometry(body.copy().apply_transform(inverse),node_name=key,geom_name=key)
    manifest=NATIVE/"Rebuilt/geometry/manifest.json"
    map_source=json.loads((manifest.parent/"sources.json").read_bytes())["map"]
    asset=HERE/"zellerbach-upper.glb"
    checks={}
    checks["proxy_copy"]=colliders[HOST][1].vertices.copy()
    try:
        replay_zellerbach_upper(scene,kept,origin,colliders,{HOST:"concrete"},{"responses_sha256":{}},
                                asset,suppressed_stock=original_stock)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong frozen map was accepted")
    try:
        replay_zellerbach_upper(scene,placements,origin,colliders,{HOST:"concrete"},map_source,
                                asset,suppressed_stock=original_stock)
    except ValueError:
        pass
    else:
        raise AssertionError("Unremoved upper stock was accepted")
    receipt=replay_zellerbach_upper(scene,kept,origin,colliders,{HOST:"concrete"},map_source,
                                    asset,suppressed_stock=original_stock)
    np.testing.assert_array_equal(colliders[HOST][1].vertices,checks["proxy_copy"])
    out=HERE/"tracked-native-probe"/"Roblox Studio"
    out.mkdir(exist_ok=True,parents=True)
    place=package(scene,"Zellerbach Upper Facade Probe",out,{k:v for k,v in template.items() if k in {p["kit"] for p in kept}},
                  kept,[dict(eye=[0,10,0],target=[0,0,0])],"upper Zellerbach visual probe",
                  collision_proxies=colliders,overview_only=True)
    packed=verify_zellerbach_upper(place,manifest,asset)
    record={"replay":receipt,"serialized":packed,"proxy_unchanged":True,
             "negative_checks":["wrong map","unfiltered original modules"]}
    (HERE/"tracked-validation.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
