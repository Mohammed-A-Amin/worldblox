"""Replay Zellerbach's upper east glazed bays and balcony, above the native approach."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from shapely import box, STRtree
import trimesh

from facade_detail import DETAIL_PREFIX, cut_openings
from worldblox.architectural_facade import WallFrame
from worldblox.architectural_materials import metric_uv
from worldblox.experiment import mesh_heights

HERE = Path(__file__).resolve().parent
FROZEN_MAP = HERE.parent / "p516-review.json"
FEATURE = "w24025430"
HOST = "r04_c03_w24025430_0_0_0_building"
WALL = HOST + "-wall-finish"
ROOF = HOST + "-roof-finish"
WALL_ID = "w24025430-0-0"
ORIGIN = np.array([783.0683062573597,57.0,405.1282866519269])
ORIGIN_EDGE = np.array([579.875,716.655])
EDGE = np.array([-0.15685943430767943,-0.9876209383506785])
OUTWARD = np.array([0.9876209383506785,-0.15685943430767943])
WALL_LENGTH = 44.313560294790115
LOW_EDGE = 83.25
TOP_EDGE = 90.79
NATIVE_PROXY_BOUNDS = [[-.000326,74.947015,-62.204200],[48.032648,106.660004,.000395]]
UPPER_ASSET_SHA = "b865fd65b01898c425b1f9334c144a9434df17b501e9b6903fd804b378adc4fb"
SOURCES = {
    "front_image": "https://commons.wikimedia.org/wiki/File:Berkeley_Zellerbach_Hall.jpg",
    "front_image_credit": "Andreas Praefcke, October 2008, CC BY 3.0",
    "front_image_sha1": "aa649bcabc71005cb7571bdae1f2abd42ed72749",
    "official_front_and_ramp_images": "https://odac.berkeley.edu/wayfinding/campus-buildings/zellerbach-hall",
    "balcony_floor_plan": "https://files.eric.ed.gov/fulltext/ED125078.pdf#page=37",
    "primary_survey": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json",
    "independent_survey": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json",
}
PARTS = {
    f"r04_c03_zellerbach_upper_{role}_building-wall-finish": faces
    for role,faces in (("cast_wall",228),("metal",720),("rail",156),("upper_glass",144))
}
UPPER_STOCK = {
    **{f"facade-{WALL_ID}-{i}-1":"Inset-ConcreteFin" for i in range(14)},
    **{f"cornice-{WALL_ID}-{i}":"SillBand" for i in range(7)},
    f"trim-{WALL_ID}-floor-band":"BeltCourse",
}
LOWER_STOCK = {f"trim-{WALL_ID}-base-0-{i}" for i in range(13)}


def same_origin(origin):
    if not np.allclose(np.asarray(origin),ORIGIN,atol=.0001,rtol=0):
        raise ValueError("Zellerbach upper facade requires the frozen campus coordinate frame")


def local_frame(origin):
    same_origin(origin)
    start = ORIGIN_EDGE - np.asarray(origin)[[0,2]]
    return WallFrame(start, EDGE, OUTWARD, WALL_LENGTH)


def wall_pose(origin):
    relative = local_frame(origin).start
    return np.array([[EDGE[0],0,EDGE[1],-EDGE@relative],
                     [0,1,0,origin[1]],
                     [OUTWARD[0],0,OUTWARD[1],-OUTWARD@relative],
                     [0,0,0,1]])


def zellerbach_upper_stock_ids(placements, origin, templates):
    """Remove only the old modules wholly above the protected native entrance."""
    same_origin(origin)
    seen = {item["id"]:item for item in placements if item.get("wall")==WALL_ID}
    if set(seen) != set(UPPER_STOCK) | LOWER_STOCK:
        raise ValueError("Zellerbach stock east modules differ from the native proof")
    for name,item in seen.items():
        expected = UPPER_STOCK.get(name, item["kit"])
        y = np.asarray(templates[expected].bounds)[:,1]
        low,high = y*item.get("heightScale",1.0)+item["xyz"][1]+origin[1]
        if name in UPPER_STOCK:
            if item["kit"].removeprefix(DETAIL_PREFIX) != expected.removeprefix(DETAIL_PREFIX) or low<LOW_EDGE-.001:
                raise ValueError(f"Zellerbach upper module would extend into the retained entrance: {name}")
        elif high>LOW_EDGE+.001:
            raise ValueError(f"Zellerbach lower module extends into the upper facade: {name}")
    return set(UPPER_STOCK)


def read_upper_asset(asset):
    asset = Path(asset)
    with asset.open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest() != UPPER_ASSET_SHA:
            raise ValueError(f"Unexpected Zellerbach upper-only archive: {asset}")
    scene=trimesh.load_scene(asset,process=False)
    if set(scene.graph.nodes_geometry)!=set(PARTS):
        raise ValueError("Zellerbach archive must contain only the four shaded upper groups")
    result = {}
    for name,count in PARTS.items():
        transform,key=scene.graph[name]
        mesh=scene.geometry[key].copy().apply_transform(transform)
        if mesh.visual.kind!="vertex" or len(mesh.faces)!=count or mesh.bounds[0,1]+ORIGIN[1]<83.199:
            raise ValueError(f"Unexpected source geometry beneath the upper Zellerbach fascia: {name}")
        result[name]=mesh
    return result


def horizontal_view(mesh, pose, positions):
    # Rotate outward depth into the up axis so mesh_heights sees the front surface.
    axis_swap=np.eye(4)[[0,2,1,3],:]
    return mesh_heights(mesh.copy().apply_transform(axis_swap@pose),positions)


def grade_visual(wall, additions, origin):
    pose=wall_pose(origin)
    bays=(np.arange(12)+.5)*(WALL_LENGTH/12)
    glass=np.c_[bays,np.full(len(bays),87.1)]
    balcony=np.c_[np.linspace(19.2,33.0,37),np.full(37,83.4)]
    probes=np.vstack((glass,balcony))
    combined=np.fmax.reduce([horizontal_view(mesh,pose,probes) for mesh in (wall,*additions.values())])
    if not np.isfinite(combined).all() or np.max(abs(combined[:12]+.34))>.005 or np.max(abs(combined[12:]-2.08))>.005:
        raise ValueError("Zellerbach upper bays or balcony are blocked by a prior native surface")
    return {"upper_glazed_bays":len(glass),"maximum_glazing_depth_error_m":float(max(abs(combined[:12]+.34))),
            "balcony_depth_checks":len(balcony),"maximum_balcony_depth_error_m":float(max(abs(combined[12:]-2.08)))}


def replay_zellerbach_upper(surface, placements, origin, proxies, finishes, map_source, asset, *, suppressed_stock):
    """Install visual-only glazing and balcony without cutting the native collision."""
    frame=local_frame(origin)
    pinned=json.loads(FROZEN_MAP.read_bytes())["regional_source_hashes"]["osm_responses_sha256"]
    if map_source["responses_sha256"] != pinned:
        raise ValueError("Zellerbach upper facade requires the frozen P516 Berkeley map")
    seen={entry["id"] for entry in placements if entry.get("wall")==WALL_ID}
    if seen!=LOWER_STOCK or set(suppressed_stock)!=set(UPPER_STOCK):
        raise ValueError("Zellerbach requires the verified upper-only stock suppression before the recess planner")
    if ROOF not in surface.graph.nodes_geometry or set(PARTS).intersection(surface.graph.nodes_geometry):
        raise ValueError("Expected the original Zellerbach roof and a fresh upper facade")
    proxy_pose,proxy=proxies[HOST]
    proxy_bounds=proxy.copy().apply_transform(wall_pose(origin)@proxy_pose).bounds
    if not np.allclose(proxy_bounds,NATIVE_PROXY_BOUNDS,atol=.02,rtol=0):
        raise ValueError("Zellerbach host shell differs from the verified campus")
    additions=read_upper_asset(asset)
    transform,key=surface.graph[WALL]
    old=surface.geometry[key]
    outline=box(-.002,LOW_EDGE-origin[1],WALL_LENGTH+.002,TOP_EDGE-origin[1]+.006)
    now,area=cut_openings(old,transform,[(frame,[outline],STRtree([outline]))])
    if area<240 or area>WALL_LENGTH*(TOP_EDGE-LOW_EDGE)+.04:
        raise ValueError(f"Unexpected Zellerbach upper wall removal area {area:.3f} m²")
    wall_from_assembly=wall_pose(origin)
    approach_checks=np.array([[station,elevation] for station in np.linspace(.24,WALL_LENGTH-.24,57)
                              for elevation in (77.5,80.1,81.31,82.99,83.18)])
    before=horizontal_view(old.copy().apply_transform(transform),wall_from_assembly,approach_checks)
    after=horizontal_view(now.copy().apply_transform(transform),wall_from_assembly,approach_checks)
    if not np.allclose(before,after,atol=.00003,rtol=0,equal_nan=True):
        raise ValueError("Zellerbach upper replay changed protected lower visual backing")
    visual_checks=grade_visual(now.copy().apply_transform(transform),additions,origin)
    finish=finishes[HOST]
    weathered=finish in {"stone","granite","brick","russet_brick","sand_brick"}
    replaced=metric_uv(now,finish,facade_detail=weathered)
    surface.delete_geometry(key)
    surface.add_geometry(replaced,node_name=WALL,geom_name=WALL,transform=transform)
    for name,mesh in additions.items():
        surface.add_geometry(mesh,node_name=name,geom_name=name)
    return {"feature":FEATURE,"sources":SOURCES,"archive_sha256":UPPER_ASSET_SHA,"visual_nodes":sorted(PARTS),
            "upper_wall_trimmed_m2":area,"upper_stock_suppressed":len(suppressed_stock),
            "lower_stock_retained":len(LOWER_STOCK),"lower_visible_backing_probes":len(approach_checks),
            "measured_probes":visual_checks,"original_native_collision":f"Collision-{HOST}","original_native_roof":ROOF,
            "upper_geometry_has_collision":False}


def verify_zellerbach_upper(place, manifest, asset):
    """Validate the serialized upper groups and retain every lower native module."""
    from benchmark_native import geometry_columns, load_place

    origin = json.loads(manifest.read_bytes())["assembled_origin_east_up_south_m"]
    same_origin(origin)
    reference = read_upper_asset(asset)
    meta,recipe,blobs,_,_ = load_place(place)
    retained = {item["id"] for item in recipe["modules"] if item.get("wall")==WALL_ID}
    if retained != LOWER_STOCK or meta["metersPerStud"] != .28:
        raise ValueError("Serialized Zellerbach approach has changed")
    original={WALL,ROOF,"Collision-"+HOST}
    seen={item["node"] for item in meta["meshes"]}
    if not original <= seen:
        raise ValueError("Serialized Zellerbach place is missing its original roof or collider")
    actual={}
    for name,expected in reference.items():
        chunks=sorted((row for row in meta["meshes"] if row["node"]==name),key=lambda row:row["chunk"])
        if not chunks or any(row.get("walkable") for row in chunks):
            raise ValueError(f"New Zellerbach visual group is missing or colliding: {name}")
        triangles=np.concatenate([(geometry_columns(row,blobs[row["key"]])[0]+row["center"])*meta["metersPerStud"] for row in chunks])
        if triangles.shape!=expected.triangles.shape or np.max(abs(triangles-expected.triangles))>.00003:
            raise ValueError(f"Serialized upper Zellerbach geometry has moved at {name}")
        actual[name]=len(triangles)
    return {"upper_visual_triangles":actual,"native_nodes_retained":sorted(original),
            "retained_lower_modules":len(retained),"suppressed_upper_modules":len(UPPER_STOCK)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("place","manifest","asset"):
        parser.add_argument(name,type=Path)
    arguments=parser.parse_args()
    print(json.dumps(verify_zellerbach_upper(**vars(arguments)),indent=2))
