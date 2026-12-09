"""Place the verified Berkeley landmark work in the native streetscape scene."""

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from research.berkeley.landmark_details import campanile, wheeler, wheeler_wall_frame
from worldblox.export import linear_colors
from worldblox.studio_preview import TEXTURE_LIMIT, check_glb

HERE = Path(__file__).resolve().parent.parent
SOUTH_HALL = "w24024509"
CAMPANILE = "w1013163515"
TOWER_ALIAS = "w24024507.0"
WHEELER = "r7981332"
WHEELER_DOOR = 12632518271
SOUTH_GLTF = "24b243aff1d3c027f4ec7ccfc54822d403e4a3568120150bf2cfdc26020996ef"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def resize_for_native_images(scene):
    """Resample oversized source PBR images without changing UVs or material roles."""
    changes = []
    resized = {}
    seen = set()
    for mesh in scene.geometry.values():
        material = mesh.visual.material
        if id(material) in seen:
            continue
        seen.add(id(material))
        for channel in ("baseColorTexture", "normalTexture", "metallicRoughnessTexture"):
            image = getattr(material, channel)
            if image is None or max(image.size) <= TEXTURE_LIMIT:
                continue
            if id(image) not in resized:
                replacement = image.copy()
                replacement.thumbnail((TEXTURE_LIMIT, TEXTURE_LIMIT), Image.Resampling.LANCZOS)
                resized[id(image)] = (image, replacement)
            replacement = resized[id(image)][1]
            setattr(material, channel, replacement)
            changes.append({"material": material.name, "channel": channel,
                            "source_size_px": image.size, "native_size_px": replacement.size})
    return changes


def grouped_meshes(groups, prefix, pose):
    for section, components in sorted(groups.items()):
        mesh = trimesh.util.concatenate(components)
        if not mesh.is_volume:
            raise ValueError(f"Landmark section is not a closed volume: {prefix}{section}")
        mesh.visual.vertex_colors = linear_colors(mesh.visual.vertex_colors)
        yield prefix + section, mesh, pose


def wheeler_south_wall_ids(walls, receipt, origin):
    """Keep the shared wall shell but remove generic modules on the authored frontage."""
    frame = receipt["wheeler_south_wall"]
    door = np.asarray(frame["door_east_south_m"])
    tangent = np.asarray(frame["tangent"])
    normal = np.asarray(frame["outward"])
    west, east = frame["limits_m"]
    result = set()
    for wall in walls:
        if wall["feature"] != WHEELER:
            continue
        a, b = np.asarray(wall["assembly_edge_m"]) + np.asarray(origin)[[0, 2]] - door
        along = np.sort(np.array([a @ tangent, b @ tangent]))
        delta = b - a
        outward = np.array([delta[1], -delta[0]]) / np.linalg.norm(delta)
        if max(abs(a @ normal), abs(b @ normal)) <= .10 and outward @ normal > .99:
            if along[0] >= west - .10 and along[1] <= east + .10:
                result.add(wall["id"])
    return result


def trim_replaced_door(scene, prefix, door, origin):
    """Select only the generic solids belonging to the south entry."""
    changes = []
    for node in scene.graph.nodes_geometry:
        if not node.startswith(prefix) or not node.endswith("_mapped_doors"):
            continue
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        world_xy = trimesh.transform_points(mesh.vertices, transform)[:, [0, 2]]
        near = np.linalg.norm(world_xy + origin[[0, 2]] - door, axis=1) < 1.5
        faces = near[mesh.faces]
        if np.any(np.any(faces, axis=1) != np.all(faces, axis=1)):
            raise ValueError(f"Unexpected geometry crosses the Wheeler doorway selection: {node}")
        remove = faces.all(axis=1)
        if not remove.any():
            continue
        keep = np.flatnonzero(~remove)
        replacement = mesh.submesh([keep], append=True, repair=False) if len(keep) else None
        changes.append((node, transform, replacement, int(remove.sum())))
    return changes


def refine_landmarks(scene, features, manifest, map_source, south_hall_directory):
    """Return geometry ownership, collision nodes and placement evidence for three landmarks."""
    pinned = json.loads((HERE / "p516-review.json").read_bytes())
    if map_source["responses_sha256"] != pinned["regional_source_hashes"]["osm_responses_sha256"]:
        raise ValueError("Berkeley landmarks require the frozen P516 map snapshot")
    source_dir = Path(south_hall_directory)
    model = json.loads((source_dir / "manifest.json").read_bytes())
    asset = source_dir / model["assembly"]
    if (tuple(model["bounds_wsen"]) != tuple(manifest["bounds_wsen"])
            or model["axes"] != manifest["axes"]
            or model["meters_per_stud"] != manifest["meters_per_stud"]):
        raise ValueError("South Hall and the campus use different geographic frames")
    if model["feature_id"] != SOUTH_HALL or model["assembly_sha256"] != SOUTH_GLTF or digest(asset) != SOUTH_GLTF:
        raise ValueError(f"Unexpected South Hall source version: {asset}")

    with asset.open("rb") as stream:
        check_glb(stream)
        source = trimesh.load_scene(stream, file_type="glb", process=False)
    if len(source.graph.nodes_geometry) != model["mesh_count"] or model["mesh_count"] != 58:
        raise ValueError("The South Hall source must contain all 58 verified meshes")

    image_changes = resize_for_native_images(source)
    polygons = {ident: geom for ident, geom, _ in features}
    mapped = {entry["id"]: entry for entry in manifest["features"]}
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    pose = np.eye(4)
    pose[:3, 3] = -origin
    south_pose = pose.copy()
    south_pose[:3, 3] += model["origin_east_up_south_m"]

    def prefix(ident):
        return f'{mapped[ident]["owner"]}_{ident.replace(":", "_")}_'

    remove = {ident: sorted(n for n in scene.graph.nodes_geometry if n.startswith(prefix(ident)))
              for ident in (SOUTH_HALL, CAMPANILE, TOWER_ALIAS)}
    tower_parts = {node.rsplit("_", 1)[-1] for node in remove[CAMPANILE]}
    tower_already_combined = {"belfry", "spire", "building"} <= tower_parts
    if (not remove[SOUTH_HALL] or not remove[CAMPANILE]
            or not (remove[TOWER_ALIAS] or tower_already_combined)):
        raise ValueError(f"Missing native landmark host: {remove}")
    walkable = set()
    new = []
    for node in sorted(source.graph.nodes_geometry):
        transform, key = source.graph[node]
        name = prefix(SOUTH_HALL) + "landmark_" + node
        new.append((name, source.geometry[key], south_pose @ transform))
        if node == "porch_stone" or node.startswith(("masonry_wall_", "elevations_base_stone_")):
            walkable.add(name)

    tower_meshes = list(grouped_meshes(campanile(polygons[CAMPANILE]), prefix(CAMPANILE) + "landmark_", pose))
    new.extend(tower_meshes)
    walkable.add(prefix(CAMPANILE) + "landmark_granite")
    doorway = next(door for piece in mapped[WHEELER]["pieces"] for door in piece["mapped_doors"]
                   if door["osm_node"] == WHEELER_DOOR)
    # Keep the same NAVD88 sill used by the archived P516 composition. The live
    # compiler estimates threshold grade separately from the landmark replay.
    doorway = {**doorway, "threshold_elevation_m": pinned["landmark_checks"]["wheeler_door_sill_m"]}
    door, tangent, normal, west, east = wheeler_wall_frame(polygons[WHEELER], doorway)
    wheeler_meshes = list(grouped_meshes(wheeler(polygons[WHEELER], doorway), prefix(WHEELER) + "landmark_", pose))
    new.extend(wheeler_meshes)
    replaced_doors = trim_replaced_door(scene, prefix(WHEELER), door, origin)

    collisions = set(scene.graph.nodes_geometry) & {name for name, _, _ in new}
    if collisions:
        raise ValueError(f"Landmark geometry already exists: {sorted(collisions)}")
    for names in remove.values():
        for name in names:
            scene.graph.transforms.remove_node(name)
    for node, _, _, _ in replaced_doors:
        scene.graph.transforms.remove_node(node)
    # Geometry can be shared across nodes. Keep any source key still referenced.
    used = {scene.graph[node][1] for node in scene.graph.nodes_geometry}
    scene.delete_geometry([key for key in scene.geometry if key not in used])
    for node, transform, replacement, _ in replaced_doors:
        if replacement is not None:
            scene.add_geometry(replacement, node_name=node, geom_name=node, transform=transform)
    for name, mesh, matrix in new:
        scene.add_geometry(mesh, node_name=name, geom_name=name, transform=matrix)

    return {
        "excluded_features": sorted(remove),
        "walkable_nodes": sorted(walkable),
        "removed_nodes": remove,
        "source_replay": "P516 Berkeley landmark geometry",
        "wheeler_replaced_door_triangles": {node: count for node, _, _, count in replaced_doors},
        "south_hall_asset_sha256": SOUTH_GLTF,
        "south_hall_resampled_pbr_maps": image_changes,
        "south_hall_shift_m": south_pose[:3, 3].tolist(),
        "mesh_counts": {SOUTH_HALL: len(source.graph.nodes_geometry), CAMPANILE: len(tower_meshes),
                        WHEELER: len(wheeler_meshes)},
        "inserted_nodes": [name for name, _, _ in new],
        "wheeler_south_wall": {
            "door_east_south_m": door.tolist(), "tangent": tangent.tolist(),
            "outward": normal.tolist(), "limits_m": [west, east],
            "sill_navd88_m": doorway["threshold_elevation_m"],
        },
    }


def refine_campanile_clock(scene, manifest, review_dir):
    """Seat the reviewed clock numerals and preserve the hands on a modeled spindle."""
    review_dir = Path(review_dir)
    review = json.loads((review_dir / "campanile-clock.json").read_bytes())
    asset = review_dir / "campanile-clock.glb"
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    if digest(asset) != review["asset_sha256"] or not np.array_equal(
            origin, review["transform_translation_to_absolute_east_up_south_m"]):
        raise ValueError("The clock candidate must match its reviewed asset and campus assembly frame")
    owner = next(item["owner"] for item in manifest["features"] if item["id"] == CAMPANILE)
    node = f"{owner}_{CAMPANILE}_landmark_clock"
    if review["target_node"] != node or node not in scene.graph.nodes_geometry:
        raise ValueError("The clock requires the archived Campanile mesh in the native scene")
    shaft_transform, shaft_key = scene.graph[node.removesuffix("_clock") + "_granite"]
    shaft = scene.geometry[shaft_key].copy().apply_transform(shaft_transform)
    mesh = trimesh.load_mesh(asset, process=False)
    part_test = mesh.copy()
    part_test.merge_vertices(merge_tex=True, merge_norm=True)
    hands = []
    attached_numerals = 0
    for part in part_test.split(only_watertight=True):
        inside = shaft.contains(part.vertices)
        if inside.any() and not inside.all():
            attached_numerals += 1
        elif not inside.any() and len(part.faces) == 8:
            hands.append(part)
        else:
            raise ValueError("Unverified clock numeral or hand attachment")
    if attached_numerals != 112 or len(hands) != 8:
        raise ValueError("The clock candidate must preserve 112 numeral strokes and eight hands")

    center = shaft.bounds.mean(axis=0)[[0, 2]]
    spindle_y = 157.9 - origin[1]
    spindles = []
    supported = set()
    for face in review["face_metrics"]:
        outward = np.asarray(face["outward_east_south"])
        start, end = center + 3.56 * outward, center + 3.79 * outward
        spindle = trimesh.creation.cylinder(radius=.12, sections=16, segment=[
            (start[0], spindle_y, start[1]), (end[0], spindle_y, end[1]),
        ])
        behind = shaft.contains(spindle.vertices)
        if not behind.any() or behind.all():
            raise ValueError("A clock spindle does not cross the stone shaft")
        reaches = set()
        for i, hand in enumerate(hands):
            if np.any(hand.bounds[1] <= spindle.bounds[0]) or np.any(spindle.bounds[1] <= hand.bounds[0]):
                continue
            overlap = trimesh.boolean.intersection([spindle, hand], engine="manifold")
            if overlap.is_volume and overlap.volume > 1e-7:
                reaches.add(i)
        if len(reaches) != 2 or supported & reaches:
            raise ValueError("A clock spindle must connect only its own pair of hands")
        supported.update(reaches)
        spindle.visual.vertex_colors = [54, 48, 31, 255]
        spindles.append(spindle)

    replacement = trimesh.util.concatenate([mesh, *spindles])
    replacement.visual.vertex_colors = linear_colors(replacement.visual.vertex_colors)
    _, old = scene.graph[node]
    scene.graph.transforms.remove_node(node)
    if not any(scene.graph[n][1] == old for n in scene.graph.nodes_geometry):
        scene.delete_geometry(old)
    scene.add_geometry(replacement, node_name=node, geom_name=node)
    return {
        "feature": CAMPANILE, "node": node, "source_sha256": review["asset_sha256"],
        "source_face_diameter_m": review["reference_diameter_m"],
        "modeled_numeral_span_m": float(np.ptp(replacement.vertices[:, 1])),
        "numeral_strokes_attached": attached_numerals, "hands_attached_by_spindle": len(supported),
        "spindle_radius_m": .12, "spindle_depth_m": .23,
        "estimate": "Simplified numeral outlines, static hands and modeled attachment spindle",
        "triangles": len(replacement.faces),
    }
