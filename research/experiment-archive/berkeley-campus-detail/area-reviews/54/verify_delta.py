"""Independently apply the packet manifest in memory and audit the reopened local section."""
import hashlib
import json

import numpy as np

from benchmark_native import geometry_columns, load_place, once
from candidate import depth, sha, write_json
from inspect_host import wall
from survey import HERE, NATIVE


def main():
    bundle = json.loads((HERE/"native-delta.json").read_text())
    review = json.loads((HERE/"review.json").read_text())
    place = once(NATIVE)
    assert bundle["host_place_sha256"] == sha(place)
    manifest,placements,blobs,images,_ = load_place(place)
    scale = manifest["metersPerStud"]
    assert scale == bundle["meters_per_stud"] == .28
    origin = np.array(review["placement"]["native_origin_east_up_south_m"])
    old = {row["key"]:row for row in manifest["meshes"]}
    suppress = set(bundle["suppress_placement_ids"])
    assert len(suppress) == len(bundle["suppress_placement_ids"])
    matched = [p for p in placements["modules"] if p["id"] in suppress]
    assert len(matched) == len(suppress)
    assert all(p["feature"]==bundle["feature"] and p["tile"]==bundle["tile"] for p in matched)
    for edited in bundle["replacement_meshes"]:
        new = edited["manifest_mesh"]
        key = new["key"]
        original = old[key]
        assert all(new[name]==original[name] for name in original if name not in {"faces","counts"})
        assert hashlib.sha256(blobs[key]).hexdigest() == edited["old_geometry_sha256"]
        path = HERE/edited["replacement_file"]
        assert sha(path) == edited["replacement_geometry_sha256"]
        blobs[key] = path.read_bytes()
        old[key] = new
    for packed in bundle["addition_meshes"]:
        info = packed["manifest_mesh"]
        key = info["key"]
        assert key not in old and all(tex in images for tex in info["maps"].values())
        path = HERE/packed["file"]
        assert sha(path) == packed["sha256"]
        blobs[key] = path.read_bytes()
        old[key] = info

    def points(info):
        data = geometry_columns(info,blobs[info["key"]])
        assert all(np.isfinite(column).all() for column in data)
        return wall((data[0].astype(float)+info["center"])*scale+origin)

    left,right,low,high = review["placement"]["cut_station_and_elevation_m"]
    cuts = {p["manifest_mesh"]["key"] for p in bundle["replacement_meshes"]}
    added = {p["manifest_mesh"]["key"] for p in bundle["addition_meshes"]}
    local = [(info,points(info)) for key,info in old.items()
             if key in cuts|added or bundle["feature"] in info["node"]]
    visible = np.concatenate([xyz for info,xyz in local if not info.get("collisionProxy")])
    collision = np.concatenate([xyz for info,xyz in local if info.get("walkable")])
    queries = np.array([(s,y) for s in np.linspace(left+.24,right-.24,29)
                        for y in np.linspace(low+.22,high-.22,39)])
    face_first = depth(visible,queries)
    collision_first = depth(collision,queries)
    assert np.isfinite(face_first).all() and np.isfinite(collision_first).all()
    assert np.max(face_first) < -.65 and np.max(collision_first) < .08
    assert np.all(collision_first <= face_first+2e-5)

    # Interior tread and approach check against packed campus terrain and hardscape.
    tile = bundle["tile"]
    ground = [info for info in old.values() if info["node"].startswith(tile+"_")
              and info["walkable"] and not info.get("collisionProxy")
              and any(label in info["node"] for label in ("ground","concrete","brick","asphalt","gravel","stairs"))]
    near_ground = []
    for info in ground:
        xyz = points(info)
        lo,hi = xyz.min(axis=1),xyz.max(axis=1)
        active = (hi[:,0]>left)&(lo[:,0]<right)&(hi[:,2]>-2.2)&(lo[:,2]<2)&(hi[:,1]<90.8)
        near_ground.append(xyz[active])
    ground = np.concatenate(near_ground)
    tread = np.array([(s,d) for s in np.linspace(33.1,35.9,7) for d in np.linspace(-2.15,.04,7)])
    approach = np.array([(s,d) for s in np.linspace(33.1,35.9,7) for d in (.16,.42,.85,1.4)])
    substrate = depth(ground[:,:,[0,2,1]],tread)
    # Restrict the tread audit to horizontal faces at its actual floor elevation.
    floor = review["placement"]["floor_m"]
    tread_faces = collision[np.max(np.abs(collision[:,:,1]-floor),axis=1)<1e-5]
    tread_surface = depth(tread_faces[:,:,[0,2,1]],tread)
    from_approach = depth(ground[:,:,[0,2,1]],approach)
    assert np.isfinite(substrate).all() and np.isfinite(tread_surface).all() and np.isfinite(from_approach).all()
    error = substrate-tread_surface
    assert np.max(error)<.02
    write_json(HERE/"delta-verification.json",{
        "status":"passed",
        "host_place_sha256":bundle["host_place_sha256"],
        "input_binary_hashes_verified":len(cuts)+len(added),
        "removed_legacy_placement_count":len(suppress),
        "native_visible_and_collision_rays":len(queries),
        "tread_probes":len(tread),
        "maximum_substrate_height_above_tread_m":float(np.max(error)),
        "approach_probes":len(approach),
        "floor_minus_near_approach_elevation_m":sorted([floor-float(from_approach.max()),floor-float(from_approach.min())]),
        "note":"In-memory delta readback, with no Studio collision decomposition or engine Play test.",
    })


if __name__ == "__main__":
    main()
