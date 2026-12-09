"""Attach the surveyed Physics South clerestory to the native roof."""

import numpy as np
import shapely
import trimesh

from realism_study import read
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights

FEATURE = "w874446648"
SIBLINGS = ("w874446647", "w24024500.0")
HOST_ROOF = "r02_c06_w874446648_0_0_0_building-roof-finish"
ORIGIN = np.array([783.0683062573597, 57.0, 405.1282866519269])
ASSET_SHA = "69bcf6eb125b8d68b97bfbf018da0f9dabf9fd535a472fc3375450a549ee85b9"
CONTROLS_SHA = "645446e5de7a2a89e793c4ab2231dbe4d1be99feff5cbcac0a17978664329fd1"
ROLES = {
    FEATURE + "_wire_glass": "r02_c06_physics_south_clerestory_glazing",
    FEATURE + "_oxidized_copper_skirt": "r02_c06_physics_south_clerestory_copper",
}


def _verified_file(path, expected):
    if not path.is_file() or checksum(path) != expected:
        raise ValueError(f"Physics South clerestory evidence changed: {path}")
    return path


def _world_mesh(scene, name):
    matrix, key = scene.graph[name]
    return scene.geometry[key].copy().apply_transform(matrix)


def _skirt_contact(skirt):
    vertices = skirt.vertices
    _, plan_ids = np.unique(vertices[:, [0, 2]], axis=0, return_inverse=True)
    bottom = np.full(plan_ids.max() + 1, np.inf)
    np.minimum.at(bottom, plan_ids, vertices[:, 1])
    is_bottom = abs(vertices[:, 1] - bottom[plan_ids]) < 1e-7
    edges = skirt.edges_unique
    bottom_edges = vertices[edges[is_bottom[edges].all(axis=1)]]
    if len(bottom_edges) != 42:
        raise ValueError("Physics South clerestory skirt cannot be attached at all 42 sections")
    weights = np.linspace(0, 1, 7)
    return (bottom_edges[:, :1] + weights[None, :, None] * (bottom_edges[:, 1:] - bottom_edges[:, :1])).reshape(-1, 3)


def _projected_footprint(mesh):
    triangles = shapely.polygons(mesh.triangles[:, :, [0, 2]])
    return shapely.union_all(triangles[shapely.area(triangles) > 1e-10])


def replay_physics_clerestory(surface, manifest, evidence_dir):
    """Install the noncolliding roof detail after the regional material passes."""
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    if (
        not np.allclose(origin, ORIGIN, rtol=0, atol=1e-7)
        or manifest["meters_per_stud"] != 0.28
        or HOST_ROOF not in surface.graph.nodes_geometry
    ):
        raise ValueError("Physics South clerestory requires the mapped host roof and Berkeley assembly frame")
    controls = read(_verified_file(evidence_dir / "geometry-check.json", CONTROLS_SHA))
    path = _verified_file(evidence_dir / "w874446648-clerestory.glb", ASSET_SHA)
    archive = trimesh.load_scene(path, process=False)
    if set(archive.graph.nodes_geometry) != set(ROLES) or set(ROLES.values()) & set(surface.graph.nodes_geometry):
        raise ValueError("Unexpected Physics South clerestory geometry roles")
    cap, skirt = (_world_mesh(archive, name) for name in ROLES)
    if len(cap.faces) != 4 or len(skirt.faces) != 84:
        raise ValueError("The Physics South clerestory geometry differs from the validated fit")

    roof = _world_mesh(surface, HOST_ROOF)
    plan = shapely.Polygon(np.asarray(controls["footprint_corners_east_south_m"]) - origin[[0, 2]])
    if _projected_footprint(cap).symmetric_difference(plan).area > 0.001:
        raise ValueError("The Physics South clerestory does not match its registered footprint")
    if not _projected_footprint(roof).buffer(0.002).covers(plan):
        raise ValueError("The Physics South clerestory hangs outside the native roof")
    contact = _skirt_contact(skirt)
    host_height = mesh_heights(roof, contact[:, [0, 2]])
    embedded = host_height - contact[:, 1]
    if not np.isfinite(embedded).all() or embedded.min() < 0.02:
        raise ValueError("Physics South clerestory skirt is detached from the actual roof")

    axis = np.asarray(controls["local_axes_east_south"])
    anchor = np.asarray(controls["anchor_east_south_m"]) - origin[[0, 2]]
    x, z = np.meshgrid(np.arange(2.15, 8.7, 0.125), np.arange(4.75, 18.45, 0.125))
    grid = np.c_[x.ravel(), z.ravel()] @ axis + anchor
    building = [
        _world_mesh(surface, name) for name in surface.graph.nodes_geometry
        if any(f"_{owner}_" in name for owner in (FEATURE, *SIBLINGS))
    ]
    current = mesh_heights(trimesh.util.concatenate(building), grid)
    cap_height = mesh_heights(cap, grid)
    clearance = cap_height - current
    if not np.isfinite(clearance).all() or clearance.min() < 0.02:
        raise ValueError("Native Physics geometry occludes the registered clerestory")

    for name, mesh in zip(ROLES.values(), (cap, skirt), strict=True):
        surface.add_geometry(mesh, node_name=name, geom_name=name)
    return {
        "feature": FEATURE,
        "nodes": list(ROLES.values()),
        "mesh_triangles": {name: len(mesh.faces) for name, mesh in zip(ROLES.values(), (cap, skirt), strict=True)},
        "source_sha256": ASSET_SHA,
        "source_roof": HOST_ROOF,
        "peak_navd88_m": float(cap.bounds[1, 1] + origin[1]),
        "skirt_contact_samples": len(embedded),
        "minimum_skirt_overlap_m": float(embedded.min()),
        "vertical_visibility_probes": len(clearance),
        "minimum_vertical_clearance_m": float(clearance.min()),
        "coverage": "Raised glazing planes and approximate copper attachment; original roof and collision retained",
        "sources": {
            "historical_description": "https://npgallery.nps.gov/GetAsset/fc9149d3-192f-487c-97cf-2622f4be72b0#page=10",
            "ground_roof_edge": "https://commons.wikimedia.org/wiki/File:LeConte_Hall_(Berkeley,_CA).jpg",
            "orthophoto": "https://gis.wildlife.ca.gov/images/rest/services/Base_Remote_Sensing/NAIP_2022_4Band/ImageServer",
        },
    }


def replay_packed_physics_clerestory(place, manifest, evidence_dir):
    """Add the same visual detail to an already compiled compatible native place."""
    import json
    from pathlib import Path
    import xml.etree.ElementTree as ET

    from benchmark_native import children_by_name, geometry_columns
    from native_doe_north_portico import _native_blob, _publish, _value
    from worldblox.studio import put_bytes
    from worldblox.studio_preview import pack_node, preview_document

    place = Path(place)
    conversion = place.with_name("conversion.json")
    original_conversion = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())["ReplicatedStorage"]
    payload = children_by_name(children_by_name(storage)["WorldbloxPreview"])
    value = _value(payload["manifest"])
    metadata = json.loads(value.text)
    if (
        metadata["metersPerStud"] != 0.28
        or json.loads(original_conversion) != {"place": place.name, **metadata}
        or set(ROLES.values()) & {entry["node"] for entry in metadata["meshes"]}
    ):
        raise ValueError("The existing native Physics South package does not match its sidecar or already has the clerestory")

    arrays, by_node = children_by_name(payload["Geometry"]), {}
    for entry in metadata["meshes"]:
        name = entry["node"]
        if entry.get("collisionProxy") or not any(f"_{owner}_" in name for owner in (FEATURE, *SIBLINGS)):
            continue
        corners = geometry_columns(entry, _native_blob(arrays[entry["key"]]))[0].astype(float)
        by_node.setdefault(name, []).append((corners + entry["center"]) * metadata["metersPerStud"])
    surface = trimesh.Scene()
    for name, triangles in by_node.items():
        positions = np.concatenate(triangles).reshape(-1, 3)
        surface.add_geometry(
            trimesh.Trimesh(positions, np.arange(len(positions)).reshape(-1, 3), process=False),
            node_name=name, geom_name=name,
        )
    source_sha = checksum(place)
    receipt = replay_physics_clerestory(surface, manifest, Path(evidence_dir))
    _, _, staged_geometry, staged_images, staged = preview_document("Physics South clerestory", 0.28)
    for name in receipt["nodes"]:
        part = _world_mesh(surface, name)
        pack_node(np.eye(4), part, {"vertex_colors": part.visual.vertex_colors}, np.zeros(3),
                  0.28, staged_geometry, staged_images, staged, name, None)
    # Use fresh stable payload keys even when a prior post-pack adapter changed
    # the relationship between numeric keys and the packed mesh count.
    staged_arrays = children_by_name(staged_geometry)
    for entry in staged["meshes"]:
        key = entry["node"] + "_" + str(entry["chunk"])
        if key in arrays or entry["maps"]:
            raise ValueError("Unexpected packed Physics South clerestory texture or duplicate key")
        blob = _native_blob(staged_arrays[entry["key"]])
        positions = geometry_columns(entry, blob)[0] + entry["center"]
        low, high = np.asarray(metadata["bounds"])
        if (positions < low - 1e-4).any() or (positions > high + 1e-4).any():
            raise ValueError("Physics South clerestory lies outside the compiled regional bounds")
        put_bytes(payload["Geometry"], key, blob)
        metadata["meshes"].append({**entry, "key": key, "walkable": False})
    metadata["triangles"] = sum(entry["faces"] for entry in metadata["meshes"])
    value.text = json.dumps(metadata, separators=(",", ":"), allow_nan=False)
    digest = _publish(place, tree, metadata, conversion, original_conversion)
    return {**receipt, "input_place_sha256": source_sha, "place_sha256": digest}
