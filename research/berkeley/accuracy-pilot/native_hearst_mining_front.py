"""Replay the ground-photo entrance of Hearst Mining on its two native wall planes."""

import numpy as np
from shapely import STRtree, box
import trimesh

from facade_detail import DETAIL_PREFIX, cut_openings
from realism_study import read
from surveyed_crossings import checksum
from worldblox.architectural_facade import WallFrame
from worldblox.architectural_materials import metric_uv

FEATURE = "w24024353"
PREFIX = "r00_c05_w24024353_0_"
HOST = PREFIX + "0_0_building"
WALLS = {
    FEATURE + "-0-9": FEATURE + "-e0009",
    FEATURE + "-0-10": FEATURE + "-e0010",
}
ORIGIN = np.array([783.0683062573597, 57.0, 405.1282866519269])
EDGE_HASH = "2a5fa47d0a3da6b0789f4d15fa1464695f11c7e9a67199db8d236c5d2dbb770b"
SCOPE_NAVD88 = (106.93, 118.0)
SOURCE_HASHES = {
    "entrance-patch.glb": "45f45217ffe3fb574166ea6b85ebb64269c5977b544135f9721a4c43fa8313e9",
    "retrofit.pdf": "6c2b414ba3636b8b2b486a22fb49350f44f1a114300e9659f6c04e50a2374953",
    "official-south.jpg": "0432bab87c6e0c632ea5045525cdb25c3905a1cd1a0dcc7fabde5ff24ccb48f4",
    "holdout.jpg": "1e5bc91ffa981ff2aab466bb074e77cd7ddfdcf5d0199f20dce17f2138eb4e6b",
    "primary.npz": "bf187d2e6db1fb48de274bea63fdbdefef7db834b85aae1c9471a2b96862d257",
    "heldout.npz": "5da15a21e085364a501244c76528c356d9b8a7e34852d5f1239d29ba697fcfe1",
}
MESH_ROLES = {"granite", "moulding", "reveal", "glass", "bronze", "wood"}


def _verify(path, sha256):
    if not path.is_file() or checksum(path) != sha256:
        raise ValueError(f"Hearst Mining source changed: {path}")


def _aperture_frames(walls, inventory, origin):
    supported = [wall for wall in walls if wall["id"] in WALLS]
    wall_ids = {wall["id"]: wall for wall in supported}
    if len(supported) != len(WALLS) or wall_ids.keys() != WALLS.keys():
        raise ValueError("The two Hearst Mining south wall planes are required for the photo patch")
    configured = {}
    for wall_id, key in WALLS.items():
        wall = wall_ids[wall_id]
        if wall["feature"] != FEATURE or wall["tile"] != "r00_c05":
            raise ValueError("The Hearst Mining photo scope no longer belongs to its original native host")
        edge = inventory[key]
        east_south = np.asarray(edge["start"]) - origin[[0, 2]]
        end = east_south + np.asarray(edge["axis"]) * edge["length_m"]
        endpoints = np.asarray(wall["assembly_edge_m"])
        if np.linalg.norm(endpoints - [east_south, end], axis=1).max() > 0.013:
            raise ValueError("The Hearst Mining south wall differs from its mapped photo-registration frame")
        frame = WallFrame.from_edge(*endpoints)
        base, top = np.asarray(SCOPE_NAVD88) - origin[1]
        scope = box(0, base, frame.length, top)
        configured[wall_id] = frame, scope
    return configured


def _module_overlaps(module, templates, configured):
    if module["wall"] not in configured or module["kit"] in {"BaseCourse", "Cornice"}:
        return False
    frame, scope = configured[module["wall"]]
    bounds = templates[module["kit"]].bounds[:, :2]
    alternate = templates.get(DETAIL_PREFIX + module["kit"])
    if alternate is not None:
        bounds = np.array([
            np.minimum(bounds[0], alternate.bounds[0, :2]),
            np.maximum(bounds[1], alternate.bounds[1, :2]),
        ])
    scale = [module.get("widthScale", 1), module.get("heightScale", 1)]
    projection = frame.project([module["xyz"]])[0, :2]
    envelope = box(*(bounds * scale + projection).ravel())
    return scope.intersection(envelope).area > 1e-6


def _load_patch(path, origin):
    archive = trimesh.load_scene(path, process=False)
    patches = {}
    for node in sorted(archive.graph.nodes_geometry):
        role = node.removeprefix("HearstMining-")
        if node == role or role not in MESH_ROLES or role in patches:
            raise ValueError(f"Unexpected Hearst Mining photo mesh role: {node}")
        transform, key = archive.graph[node]
        mesh = archive.geometry[key].copy().apply_transform(transform)
        if mesh.visual.kind != "vertex" or not np.isfinite(mesh.vertices).all() or not len(mesh.faces):
            raise ValueError(f"Invalid Hearst Mining photo geometry: {node}")
        mesh.apply_translation(ORIGIN - origin)
        patches[role] = mesh
    if patches.keys() != MESH_ROLES:
        raise ValueError("The archived Hearst Mining entrance lacks an authored role")
    return patches


def prepare_hearst_mining_front(scene, manifest, walls, placed, templates, observations, evidence_dir):
    """Replace the scoped two-plane south wall appearance before procedural cuts."""
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    if not np.allclose(origin, ORIGIN, rtol=0, atol=1e-6) or manifest["meters_per_stud"] != 0.28:
        raise ValueError("Hearst Mining photo geometry uses a different native frame")
    _verify(observations / "edges.json", EDGE_HASH)
    for file, digest in SOURCE_HASHES.items():
        _verify(evidence_dir / file, digest)
    inventory = read(observations / "edges.json")["features"]
    configured = _aperture_frames(walls, inventory, origin)
    cutters = [(frame, [scope], STRtree([scope])) for frame, scope in configured.values()]
    transform, key = scene.graph[HOST]
    _, cut_area = cut_openings(scene.geometry[key], transform, cutters)
    planned = sum(scope.area for _, scope in configured.values())
    if abs(cut_area - planned) > 0.002 * planned:
        raise ValueError("Hearst Mining entrance does not cover both source-supported native wall planes")

    meshes = _load_patch(evidence_dir / "entrance-patch.glb", origin)
    suppressed = {item["id"] for item in placed if _module_overlaps(item, templates, configured)}
    for role, mesh in meshes.items():
        name = f"{PREFIX}ground_photo_{role}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    placed[:] = [item for item in placed if item["id"] not in suppressed]
    return PREFIX, cutters, {
        "feature": FEATURE,
        "walls": list(WALLS),
        "photo": "https://odac.berkeley.edu/wayfinding/campus-buildings/hearst-memorial-mining-building",
        "photo_capture_date": None,
        "holdout_photo": "https://commons.wikimedia.org/wiki/File:Hearst_Memorial_Mining_Building_(Berkeley,_CA).JPG",
        "holdout_capture_date": "2009-04-26",
        "photo_arch_iou": [.931, .892, .885],
        "engineering_plan": "https://www.iitk.ac.in/nicee/wcee/article/1636.pdf#page=2",
        "source_sha256": SOURCE_HASHES.copy(),
        "sill_navd88_m": 107.14,
        "replaced_wall_m2": planned,
        "mesh_triangles": {role: len(mesh.faces) for role, mesh in meshes.items()},
        "prior_modules_removed": len(suppressed),
        "removed_module_ids": sorted(suppressed),
        "scope": "South entrance appearance; closed native collision, approach and corner clearance checked",
    }


def match_hearst_mining_granite(surface, finish):
    """Use the adjoining walls' material frame across the two fitted front planes."""
    target = f"{PREFIX}ground_photo_granite"
    donor = HOST + "-wall-finish"
    host_transform, host_key = surface.graph[donor]
    target_transform, target_key = surface.graph[target]
    mesh = surface.geometry[target_key]
    local = mesh.copy().apply_transform(np.linalg.solve(host_transform, target_transform))
    textured = metric_uv(local, finish, facade_detail=True)
    host_material = surface.geometry[host_key].visual.material
    if len(textured.faces) != len(mesh.faces) or textured.visual.material.name != host_material.name:
        raise ValueError("Hearst Mining front needs the adjoining native walls' material")
    surface.delete_geometry(target_key)
    surface.add_geometry(textured, node_name=target, geom_name=target, transform=host_transform)
    return {"target": target, "donor": donor, "target_triangles": len(mesh.faces), "material": host_material.name}
