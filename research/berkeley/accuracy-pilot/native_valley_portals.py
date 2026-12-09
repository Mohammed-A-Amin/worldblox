"""Replay the measured north portals of Valley Life Sciences Building."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh

from facade_detail import DETAIL_PREFIX
from worldblox.experiment import mesh_heights

HERE = Path(__file__).resolve().parent
CONTROL = HERE / "native-valley-portal-controls.json"
FROZEN_MAP = HERE.parent / "p516-review.json"
HOST = "r03_c02_r94099_0_0_0_building"
NATIVE_NODES = {
    "Valley-North-Portal-Relief": "r03_c02_valley_north_portal_building-wall-finish",
    "Valley-North-Transom-Grilles": "r03_c02_valley_north_grilles_building-wall-finish",
}


def controls():
    return json.loads(CONTROL.read_bytes())


def check_origin(origin, control):
    expected = control["coordinate_transform"]["native_origin_east_up_south_m"]
    if not np.allclose(origin, expected, rtol=0, atol=.0001):
        raise ValueError("Valley portal asset uses the frozen Berkeley assembly origin")


def valley_portal_stock_ids(placed, origin):
    """Find all eight false sash placements before the generic recess planner."""
    data = controls()
    check_origin(origin, data)
    expected = data["stock_sash_placements"]
    found = {p["id"]:p for p in placed if p["id"] in expected}
    if set(found) != set(expected):
        raise ValueError("Valley portal stock sash placements have changed")
    for key, entry in expected.items():
        placed_sash = found[key]
        for name, value in entry.items():
            other = placed_sash.get(name)
            if name == "kit" and isinstance(other, str):
                other, value = other.removeprefix(DETAIL_PREFIX), value.removeprefix(DETAIL_PREFIX)
            if name == "depthScale":
                other = np.clip(placed_sash.get(name, 1.), .87, 1.11)
            equal = other == value if isinstance(value,str) else (
                other is not None and np.allclose(value,other,atol=.0001,rtol=0))
            if not equal:
                raise ValueError(f"Valley portal stock sash changed in {key} at {name}")
    return set(found)


def archive_meshes(asset, control):
    with asset.open("rb") as stream:
        digest = file_digest(stream,"sha256").hexdigest()
    if digest != control["asset_sha256"]:
        raise ValueError(f"Unexpected Valley north portal asset: {asset}")
    scene = trimesh.load_scene(asset,process=False)
    if set(scene.graph.nodes_geometry) != set(NATIVE_NODES):
        raise ValueError("Expected the two frozen Valley portal relief nodes")
    out = {}
    for name in NATIVE_NODES:
        pose,key = scene.graph[name]
        mesh = scene.geometry[key].copy().apply_transform(pose)
        if not mesh.is_volume or mesh.visual.kind != "vertex":
            raise ValueError(f"Invalid Valley portal relief geometry at {name}")
        out[name] = mesh
    return out


def projected_area(mesh):
    points = mesh.triangles[:, :, [0,2]]
    triangles = shapely.polygons(points)
    return shapely.union_all(triangles[shapely.area(triangles)>1e-8])


def as_wall_mesh(scene, node, local_to_wall):
    pose,key = scene.graph[node]
    return scene.geometry[key].copy().apply_transform(local_to_wall @ pose)


def verify_baked_details(scene, patch, local_to_wall, control):
    """Keep the original door lip below the new center-portal threshold."""
    expected = control["retained_mapped_detail"]
    names = {node for node in scene.graph.nodes_geometry
             if "_r94099_" in node and node.endswith(("_mapped_doors","_surveyed_wall_bands"))}
    if names != set(expected):
        raise ValueError("Valley mapped door or survey relief nodes differ from the verified host")
    outline = projected_area(patch[0])
    overlaps = {}
    for name in sorted(names):
        body = as_wall_mesh(scene,name,local_to_wall)
        near = body.triangles[body.triangles[:,:,1].min(axis=1)>2.7]
        geometry = trimesh.Trimesh(near.reshape(-1,3),np.arange(near.size//3).reshape(-1,3),process=False)
        overlap = projected_area(geometry).intersection(outline)
        expected_area = sum(row["overlap_m2"] for row in expected[name])
        if abs(overlap.area-expected_area)>.001:
            raise ValueError(f"Valley portal conflict with existing baked detail at {name}")
        if overlap.area:
            if overlap.bounds[3]>control["threshold_elevation_m"]-.04:
                raise ValueError(f"Valley portal conflict extends above the known threshold lip at {name}")
            overlaps[name] = float(overlap.area)
    return overlaps


def replay_valley_north_portals(surface, placed, origin, proxies, map_source, asset, *, suppressed_stock):
    """Attach sealed photo-derived relief after tint_shell without replacing host geometry."""
    control = controls()
    pinned = json.loads(FROZEN_MAP.read_bytes())["regional_source_hashes"]["osm_responses_sha256"]
    if map_source["responses_sha256"] != pinned:
        raise ValueError("Valley portal replay requires the frozen P516 Berkeley map snapshot")
    check_origin(origin, control)
    expected_ids = set(control["stock_sash_placements"])
    if set(suppressed_stock) != expected_ids or any(p["id"] in expected_ids for p in placed):
        raise ValueError("Valley sash conflicts must be removed before native recess planning")
    if HOST+"-wall-finish" not in surface.graph.nodes_geometry or set(NATIVE_NODES.values()).intersection(
            surface.graph.nodes_geometry):
        raise ValueError("Expected the original Valley host walls with no photo relief")
    patch = archive_meshes(Path(asset),control)
    local_to_world = trimesh.transformations.translation_matrix(origin)
    local_to_wall = np.array(control["coordinate_transform"]["world_to_wall"]) @ local_to_world
    proxy_pose,proxy = proxies[HOST]
    wall_proxy = proxy.copy().apply_transform(local_to_wall @ proxy_pose)
    photo = [mesh.copy().apply_transform(local_to_wall) for mesh in patch.values()]
    relief = trimesh.util.concatenate(photo)
    clearances = {}
    for name,values in control["source_native_proxy_probes_m"].items():
        probe = np.asarray(values)
        backing = mesh_heights(wall_proxy,probe[:,:2])
        if not np.isfinite(backing).all() or abs(backing-probe[:,2]).max()>.001:
            raise ValueError(f"Valley portal host support has shifted at {name}")
        front = mesh_heights(relief,probe[:,:2])
        gap = front-backing
        if not np.isfinite(gap).all() or gap.min()<=.015:
            raise ValueError(f"Valley portal relief intersects the native host at {name}")
        clearances[name] = {"sample_count":len(gap),"minimum_clearance_m":float(gap.min())}
    overlaps = verify_baked_details(surface,photo,local_to_wall,control)
    for name,mesh in patch.items():
        node = NATIVE_NODES[name]
        surface.add_geometry(mesh,node_name=node,geom_name=node)
    return {"feature":control["feature"],"source":control["source"],"archive_trials":control["archive_trials"],
            "asset_sha256":control["asset_sha256"],"visual_nodes":list(NATIVE_NODES.values()),
            "portal_count":3,"suppressed_stock_sashes":sorted(expected_ids),"host_clearance":clearances,
            "retained_threshold_lip_overlap_m2":overlaps}


def verify_native_valley_portals(place, geometry_manifest, asset):
    """Compare the final serialized portal groups and verify their host remains in place."""
    from benchmark_native import geometry_columns, load_place

    control = controls()
    origin = json.loads(geometry_manifest.read_bytes())["assembled_origin_east_up_south_m"]
    check_origin(origin,control)
    expected = archive_meshes(asset,control)
    payload,modules,blobs,_,_ = load_place(place)
    if payload["metersPerStud"] != control["coordinate_transform"]["meters_per_stud"]:
        raise ValueError("Valley portal output has the wrong native scale")
    suppressed = set(control["stock_sash_placements"])
    names = {part["node"] for part in payload["meshes"]}
    hosts = {HOST+"-wall-finish","Collision-"+HOST,*control["retained_mapped_detail"]}
    if not hosts <= names or any(p["id"] in suppressed for p in modules["modules"]):
        raise ValueError("Valley portal output lost native backing or retained a false sash")
    grades = {}
    for source,node in NATIVE_NODES.items():
        parts = sorted((part for part in payload["meshes"] if part["node"]==node),key=lambda row:row["chunk"])
        if not parts or any(part.get("walkable") for part in parts):
            raise ValueError(f"Valley relief needs a visible, non-colliding native node at {node}")
        triangles = np.concatenate([(geometry_columns(part,blobs[part["key"]])[0]+part["center"])
                                    *payload["metersPerStud"] for part in parts])
        goal = expected[source].triangles
        if triangles.shape != goal.shape:
            raise ValueError(f"Unexpected Valley portal triangle count at {node}")
        error = np.linalg.norm(triangles-goal,axis=2)
        if error.max()>.00003:
            raise ValueError(f"Valley portal geometry moved while serializing {node}")
        grades[node] = {"triangles":len(triangles),"max_corner_error_m":float(error.max())}
    return {"parts":grades,"suppressed_sashes":len(suppressed),"held_native_nodes":sorted(hosts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("place",type=Path)
    parser.add_argument("geometry_manifest",type=Path)
    parser.add_argument("asset",type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_native_valley_portals(args.place,args.geometry_manifest,args.asset),indent=2))
