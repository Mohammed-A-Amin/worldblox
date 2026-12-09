"""Replay the surveyed south entrance canopy supported by McCone ground photos."""

from hashlib import file_digest

import numpy as np
import trimesh

from realism_study import read
from worldblox.experiment import mesh_heights


FEATURE = "w24025437"
HOST = "r00_c04_w24025437_0_0_0_building"
ASSET_SHA = "ee016dd0693aa5789c52de1406a1e4e1d58beb259886c65e0ee04693ad18a594"
FLOOR_TILES = {"r00_c03", "r00_c04", "r00_c05", "r01_c03", "r01_c04", "r01_c05"}
FLOOR_ROLES = {"ground", "concrete", "pavers", "asphalt", "gravel", "brick"}
FACE_COUNTS = {
    "r00_c04_w24025437_south_canopy_slab": 12,
    "r00_c04_w24025437_south_canopy_guardrail": 756,
}


def apron_clearance(scene, frame, fit, origin):
    station, depth = np.meshgrid(
        np.linspace(fit["slab_start_m"] + .1, fit["slab_end_m"] - .1, 130),
        np.linspace(.03, fit["slab_front_depth_from_mapped_wall_m"] - .01, 9),
    )
    xy = (np.asarray(frame["station_zero_east_south_m"]) - origin[[0, 2]]
          + station.ravel()[:, None] * frame["axis_east_south"]
          + depth.ravel()[:, None] * frame["outward_east_south"])
    floor = []
    for node in scene.graph.nodes_geometry:
        fields = node.split("_")
        if node[:7] in FLOOR_TILES and len(fields) > 2 and fields[2] in FLOOR_ROLES:
            pose, key = scene.graph[node]
            floor.append(scene.geometry[key].copy().apply_transform(pose))
    if not floor:
        raise ValueError("McCone's native entrance floor is missing")
    ground = mesh_heights(trimesh.util.concatenate(floor), xy)
    headroom = fit["slab_top_elevation_m"] - .23 - origin[1] - ground
    if not np.isfinite(headroom).all() or headroom.min() < 2.5:
        raise ValueError("McCone canopy no longer clears its measured approach")
    return dict(samples=len(headroom), minimum_clearance_m=float(headroom.min()))


def replay_mccone_canopy(scene, manifest, directory):
    evidence = read(directory/"review.json")
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    if (HOST not in scene.graph.nodes_geometry or manifest["meters_per_stud"] != .28 or
            not np.array_equal(origin, evidence["assembly_origin_east_up_south_m"])):
        raise ValueError("McCone south canopy needs its original geographic host")
    source = directory/"mccone-south-canopy.glb"
    with source.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ASSET_SHA:
            raise ValueError("McCone south canopy source geometry changed")
        stream.seek(0)
        candidate = trimesh.load_scene(stream, file_type="glb", process=False)
    if set(candidate.graph.nodes_geometry) != set(FACE_COUNTS):
        raise ValueError("McCone canopy and guard need their original measured components")
    parts = {}
    for name, count in FACE_COUNTS.items():
        transform, key = candidate.graph[name]
        mesh = candidate.geometry[key].copy().apply_transform(transform)
        if len(mesh.faces) != count or not mesh.is_volume or mesh.visual.kind != "vertex":
            raise ValueError(f"Invalid McCone entrance mesh: {name}")
        parts[name] = mesh

    frame = evidence["frame"]
    fit = evidence["observed"]["primary_fit"]
    station = np.linspace(fit["slab_start_m"] + .02, fit["slab_end_m"] - .02, 101)
    outward = np.asarray(frame["outward_east_south"])
    toe = (np.asarray(frame["station_zero_east_south_m"]) + station[:, None] * frame["axis_east_south"]
           + outward * (fit["slab_front_depth_from_mapped_wall_m"] + 1))
    eyes = np.c_[toe[:, 0], np.full(len(toe), fit["slab_top_elevation_m"] - .1), toe[:, 1]] - origin
    pose, geometry = scene.graph[HOST]
    host = scene.geometry[geometry].copy().apply_transform(pose)
    direction = [-outward[0], 0, -outward[1]]
    hits, indices, _ = host.ray.intersects_location(eyes, np.tile(direction, (len(eyes), 1)), multiple_hits=False)
    backed = (hits[:, [0, 2]] + origin[[0, 2]] - frame["station_zero_east_south_m"]) @ outward + .12
    if len(indices) != len(eyes) or backed.min() < .115 or backed.max() > .17:
        raise ValueError("McCone canopy no longer seats on its original south wall")
    clearance = apron_clearance(scene, frame, fit, origin)
    for name, mesh in parts.items():
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    independent = {
        key: {k: row[k] for k in ("returns", "hits", "within_0_25m", "mae_on_hits_m")}
        for key, row in evidence["independent_2018"].items()
    }
    return dict(feature=FEATURE, nodes=FACE_COUNTS, source_sha256=ASSET_SHA, backing_sample_count=len(eyes),
                backing_min_overlap_m=float(backed.min()), backing_max_overlap_m=float(backed.max()),
                ground_reference="https://odac.berkeley.edu/wayfinding/campus-buildings/mccone-hall",
                independent_2018=independent, apron_clearance=clearance, visual_only=True,
                limits=evidence["scope_limitations"])
