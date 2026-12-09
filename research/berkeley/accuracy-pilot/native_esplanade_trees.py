"""Replay the photo-informed Esplanade grove without replacing neighboring vegetation."""

from hashlib import file_digest
import json

import numpy as np
from scipy.spatial import cKDTree
import shapely
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.mapdata import _prop
from worldblox.terrain_fit import raster_centers


TILE = "r02_c05"
AREA = (773, 298, 817, 357)
MEASURED_FRAME = (783.0683062573597, 57., 405.1282866519269)
GEOMETRY_SHA = "e0f20b3b42b4d4422d4c76409ff3b6e6db67dc8d2e6a72a609ea29d5104072c4"
GRADE_SHA = "7c184b48f05c281e50b634fd1589c7a70d94b2ba21c1c1f3e2c18e5077493086"
SOURCE_FLIGHT_SHA = "0b48bb3478b8e52dd8ef00370e6e3af201c8156bd14c15ababdcade7cce02760"
TOLERANCE_M = .00004
HEADROOM_M = 2.5


def checked(path, expected):
    with path.open("rb") as file:
        actual = file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Esplanade trial source changed: {path}")
    return path


def world_mesh(scene, node):
    transform, key = scene.graph[node]
    return scene.geometry[key].copy().apply_transform(transform)


def same_face(a, b):
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    matches = distances <= TOLERANCE_M
    return matches.any(axis=0).all() and matches.any(axis=1).all()


def triangle_selection(scene, nodes, expected):
    """Require one unique packed face for every corner-matched source face."""
    meshes = [world_mesh(scene, node) for node in nodes]
    source_triangles = np.concatenate([mesh.triangles for mesh in meshes])
    index = cKDTree(source_triangles.mean(axis=1))
    want = np.concatenate([mesh.triangles for mesh in expected])
    matched = []
    for face, hits in zip(want, index.query_ball_point(want.mean(axis=1), r=TOLERANCE_M), strict=True):
        options = [i for i in hits if same_face(face, source_triangles[i])]
        if len(options) != 1:
            raise ValueError("An Esplanade source face has ambiguous or missing native correspondence")
        matched.append(options[0])
    if len(set(matched)) != len(want):
        raise ValueError("Multiple Esplanade source faces resolve to the same native face")
    keep = np.ones(len(source_triangles), dtype=bool)
    keep[matched] = False
    boundaries = np.cumsum([len(mesh.faces) for mesh in meshes])[:-1]
    return dict(zip(nodes, np.split(keep, boundaries), strict=True)), len(want)


def route_clearance(scene, scenery, origin, old, new):
    zone = shapely.box(*AREA)
    paths = [feature.geometry for feature in scenery.features if feature.kind == "road"
             and feature.tags.get("highway") in {"footway", "path", "pedestrian"}
             and zone.intersects(feature.geometry)]
    route = shapely.union_all(paths).buffer(.85).intersection(zone)
    xy = raster_centers(zone.bounds, .28, (.14, .14))
    xy = xy[shapely.intersects_xy(route, *xy.T)] - origin[[0, 2]]
    ground = []
    for node in scene.graph.nodes_geometry:
        if node.startswith(TILE + "_") and node.split("_")[2] in {
            "ground", "pavers", "concrete", "asphalt", "gravel", "brick", "wood", "wood-deck",
        }:
            ground.append(world_mesh(scene, node))
    floor = mesh_heights(trimesh.util.concatenate(ground), xy)
    valid = np.isfinite(floor)
    if valid.sum() < 7000:
        raise ValueError("The Esplanade candidate no longer matches the tested walk geometry")
    distances = []
    for group in (old, new):
        cover = trimesh.util.concatenate(group)
        cover.vertices[:, 1] *= -1
        cover.invert()
        distances.append(-mesh_heights(cover, xy[valid]) - floor[valid])
    below = [np.isfinite(distance) & (distance < HEADROOM_M) for distance in distances]
    if (below[1] & ~below[0]).any():
        raise ValueError("The Esplanade candidate creates a new low branch over a packed walking route")
    return dict(samples=int(valid.sum()), headroom_m=HEADROOM_M,
                below_threshold=[int(mask.sum()) for mask in below],
                min_clearance_m=[float(np.nanmin(distance)) for distance in distances])


def replay_esplanade_trees(scene, manifest, grid, scenery, survey, directory):
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    if not np.allclose(origin, MEASURED_FRAME, atol=1e-6, rtol=0):
        raise ValueError("Esplanade foliage trial uses a different campus frame")
    if survey.provenance["primary_lidar"]["snapshot_manifest_sha256"] != SOURCE_FLIGHT_SHA:
        raise ValueError("Esplanade foliage trial uses a different primary LiDAR snapshot")
    receipt = json.loads(checked(directory / "canopy-grade.json", GRADE_SHA).read_bytes())
    for name, item in receipt["photos"].items():
        checked(directory / name, item["sha256"])
    asset = checked(directory / "esplanade-after.glb", GEOMETRY_SHA)
    model = trimesh.load_scene(asset, process=False)
    tile, = (item for item in grid.tiles() if item.key == TILE)
    records = {item["id"]: item for item in receipt["trees"]}
    features = {item.id: item for item in scenery.features if item.id in records}
    if set(features) != set(records) or len(records) != 47:
        raise ValueError("Esplanade foliage trial needs all 47 original mapped trees")
    old = {"bark": [], "foliage": []}
    new = {}
    for ident, record in records.items():
        feature = features[ident]
        if feature.kind != "tree" or not np.allclose(feature.geometry.coords[0], record["center_east_south_m"],
                                                    atol=1e-6, rtol=0):
            raise ValueError(f"Esplanade stem position or type changed for {ident}")
        original = {role: mesh.apply_translation(-origin) for role, mesh in _prop(feature, tile, survey)}
        for role in old:
            old[role].append(original[role])
        current = [original["bark"]]
        for role in ("foliage", "branches"):
            node = f"{TILE}_{role}_{ident}"
            new[node] = world_mesh(model, node)
            current.append(new[node])
        prior_bounds = np.asarray(record["bounds"]) - origin
        if not np.allclose(trimesh.util.concatenate(current).bounds, prior_bounds, atol=TOLERANCE_M, rtol=0):
            raise ValueError(f"Esplanade replacement changed the existing metric envelope of {ident}")

    counts = {}
    plans = {}
    for role, expected in old.items():
        neighbors = [node for node in scene.graph.nodes_geometry if node.startswith(f"{TILE}_{role}_")]
        masks, exact = triangle_selection(scene, neighbors, expected)
        counts[role] = dict(matched=exact, unrelated=sum(int(keep.sum()) for keep in masks.values()))
        if role == "foliage":
            plans = masks

    route = route_clearance(scene, scenery, origin, old["foliage"], list(new.values()))
    for node, keep in plans.items():
        _, key = scene.graph[node]
        if keep.all():
            continue
        if not keep.any():
            scene.graph.transforms.remove_node(node)
            continue
        if sum(scene.graph[item][1] == key for item in scene.graph.nodes_geometry) != 1:
            raise ValueError("Esplanade foliage tile geometry unexpectedly has more than one instance")
        old_mesh = scene.geometry[key]
        retained = old_mesh.submesh([np.flatnonzero(keep)], append=True, repair=False)
        if not np.array_equal(retained.triangles, old_mesh.triangles[keep]):
            raise ValueError("Unrelated mapped or survey canopy triangles changed during Esplanade substitution")
        scene.geometry[key] = retained
    for node, mesh in new.items():
        scene.add_geometry(mesh, node_name=node, geom_name=node)
    return dict(trees=list(records), source_geometry_sha256=GEOMETRY_SHA, source_grade_sha256=GRADE_SHA,
                replacement_nodes={name: len(mesh.faces) for name, mesh in new.items()},
                matched_faces=counts, replaced_crown_faces=counts["foliage"]["matched"],
                preserved_tile_crown_faces=counts["foliage"]["unrelated"], trunks_retained=True,
                preserved_other_tile_bark_faces=counts["bark"]["unrelated"], route=route,
                limits=receipt["notes"])
