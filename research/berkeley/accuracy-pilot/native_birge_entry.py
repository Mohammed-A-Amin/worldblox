"""Replay the photo and floor-plan-supported north exterior entrance at Birge Hall."""

import numpy as np
from shapely import STRtree, box
import trimesh

from facade_detail import DETAIL_PREFIX, cut_openings
from realism_study import read
from surveyed_crossings import checksum
from worldblox.architectural_facade import WallFrame, panel, returns
from worldblox.architectural_materials import metric_uv

FEATURE = "w24024501"
EDGE = FEATURE + "-e0005"
APRON_NODE = "r02_c05_concrete_3"
EDGE_HASH = "2a5fa47d0a3da6b0789f4d15fa1464695f11c7e9a67199db8d236c5d2dbb770b"
SOURCE_HASHES = {
    "space-plan.pdf": "19d7ddfa964b87783eb0b23a1531a6a5cf928c055c2c5e1298ca4c0bebd49b11",
    "birge-access.jpg": "9c64c4f4dbf0e2ca754d79c2bf0fc96e1f82041c07247346e770e6c5b0255034",
    "primary-birge-north.npz": "4517f990bb47fb6503a094a99c3c9dac959653694d10fbab03dd10be8f74bb56",
    "heldout-birge-north.npz": "52f7f30399137d642dc331f8a72e3c62197053c7b0be3af1d75029fea3f1274b",
}
# The plan's lobby opening fixes station and width. The head height uses the
# visible photo frame aspect and the threshold uses the primary apron survey.
MOUTH = (0.68288, 98.42, 2.69666, 100.76467)
FRAME_DEPTH = -0.35
# Only the thin overlapping edge of the existing 18 cm concrete connector.
# Station runs west to east, y is NAVD88, and the last axis is outward distance.
APRON_EDGE = [
    (0.8473, 98.6364, 0.0672),
    (0.8473, 98.8164, 0.0672),
    (0.6908, 98.6449, 2.0401),
    (0.6908, 98.8249, 2.0401),
    (0.6494, 98.6472, 2.5617),
    (0.6494, 98.8272, 2.5617),
]
CLEARANCE_STATION = 0.56


def _verify_source(path, expected):
    if not path.is_file() or checksum(path) != expected:
        raise ValueError(f"Birge north entry source changed: {path}")


def _door_meshes(frame, aperture):
    s0, sill, s1, head = aperture.bounds
    wide, high = s1 - s0, head - sill
    trim = []
    for u, v0, v1, thickness in (
        (0.017, 0.015, 0.985, 0.065),
        (0.205, 0.025, 0.290, 0.043),
        (0.218, 0.290, 0.985, 0.055),
        (0.533, 0.290, 0.985, 0.055),
        (0.811, 0.290, 0.985, 0.055),
        (0.817, 0.025, 0.290, 0.043),
        (0.983, 0.015, 0.985, 0.065),
    ):
        s = s1 - wide * u
        trim.append(panel(
            frame, box(s - thickness / 2, head - high * v1, s + thickness / 2, head - high * v0),
            FRAME_DEPTH + 0.02, "metal",
        ))
    for v, u0, u1, thickness in (
        (0.017, 0.015, 0.985, 0.069),
        (0.287, 0.021, 0.980, 0.050),
        (0.662, 0.200, 0.813, 0.082),
        (0.956, 0.020, 0.980, 0.070),
    ):
        y = head - high * v
        trim.append(panel(
            frame, box(s1 - wide * u1, y - thickness / 2, s1 - wide * u0, y + thickness / 2),
            FRAME_DEPTH + 0.026, "metal",
        ))
    components = {
        "concrete": returns(frame, aperture.exterior.coords, 0, FRAME_DEPTH, "concrete"),
        "glass": panel(frame, aperture, FRAME_DEPTH, "glass"),
        "metal": trimesh.util.concatenate(trim),
    }
    return {role: metric_uv(mesh, role) for role, mesh in components.items()}


def _retract_apron_edge(mesh, pose, frame, origin_y):
    """Shift the six audited edge positions while preserving every elevation and face."""
    world = trimesh.transform_points(mesh.vertices, pose)
    local = frame.project(world)
    absolute = local + [0, origin_y, 0]
    matches = np.zeros(len(local), dtype=bool)
    # Native mesh cutting can leave duplicate vertices at identical positions.
    for surveyed in APRON_EDGE:
        selected = (abs(absolute - surveyed).max(axis=1) < 0.003)
        if not selected.any():
            raise ValueError("Birge apron edge differs from the verified concrete connector")
        matches |= selected
    fixed = mesh.copy()
    delta = CLEARANCE_STATION - local[matches, 0]
    world[matches] += delta[:, None] * np.array([frame.along[0], 0, frame.along[1]])
    fixed.vertices = trimesh.transform_points(world, np.linalg.inv(pose))
    changed_faces = matches[mesh.faces].any(axis=1)
    if np.any(fixed.area_faces[changed_faces] < 1e-7) or np.any(
        np.einsum("ij,ij->i", fixed.face_normals[changed_faces], mesh.face_normals[changed_faces]) < 0
    ):
        raise ValueError("Birge apron repair would fold or collapse a concrete connector face")
    return fixed, {
        "node": APRON_NODE,
        "moved_geometric_positions": len(APRON_EDGE),
        "max_horizontal_movement_m": float(np.max(abs(delta))),
        "changed_faces": int(changed_faces.sum()),
    }


def _covered_module(module, wall_id, frame, templates, aperture):
    if module["wall"] != wall_id:
        return False
    base = templates[module["kit"]].bounds[:, :2]
    alternate = templates.get(DETAIL_PREFIX + module["kit"])
    if alternate is not None:
        base = np.array([
            np.minimum(base[0], alternate.bounds[0, :2]),
            np.maximum(base[1], alternate.bounds[1, :2]),
        ])
    station, height = frame.project([module["xyz"]])[0, :2]
    scale = [module.get("widthScale", 1), module.get("heightScale", 1)]
    envelope = box(*(base * scale + [station, height]).ravel())
    return aperture.intersection(envelope).area > 1e-6


def prepare_birge_entry(scene, manifest, walls, placed, templates, observations, evidence_dir):
    """Fit the archived north doorway and remedy its one high concrete edge."""
    _verify_source(observations / "edges.json", EDGE_HASH)
    for file, digest in SOURCE_HASHES.items():
        _verify_source(evidence_dir / file, digest)
    edge = read(observations / "edges.json")["features"][EDGE]
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    start = np.asarray(edge["start"]) - origin[[0, 2]]
    along = np.asarray(edge["axis"])
    end = start + along * edge["length_m"]
    wall, = (
        item for item in walls
        if item["feature"] == FEATURE
        and np.linalg.norm(np.asarray(item["assembly_edge_m"]) - [start, end], axis=1).max() < 0.06
    )
    frame = WallFrame.from_edge(*wall["assembly_edge_m"])
    survey_frame = WallFrame.from_edge(start, end)
    x0, sill, x1, head = MOUTH
    opening_points = survey_frame.position([[x0, sill - origin[1]], [x1, head - origin[1]]], 0)
    aperture = box(*frame.project(opening_points)[:, :2].ravel())
    feature, piece, _ = wall["id"].rsplit("-", 2)
    prefix = f"{wall['tile']}_{feature}_{piece}_"
    host, = (
        node for node in scene.graph.nodes_geometry if node.startswith(prefix) and node.endswith("_building")
    )
    pose, key = scene.graph[host]
    cutters = [(frame, [aperture], STRtree([aperture]))]
    _, area = cut_openings(scene.geometry[key], pose, cutters)
    if abs(area - aperture.area) > 0.002 * aperture.area:
        raise ValueError("Birge north entrance lacks support on the native shell")
    apron_transform, apron_key = scene.graph[APRON_NODE]
    concrete, apron_receipt = _retract_apron_edge(scene.geometry[apron_key], apron_transform, survey_frame, origin[1])

    remaining = [
        module for module in placed
        if not _covered_module(module, wall["id"], frame, templates, aperture)
    ]
    meshes = _door_meshes(frame, aperture)
    scene.geometry[apron_key] = concrete
    for role, mesh in meshes.items():
        name = f"{prefix}ground_photo_{role}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    removed = len(placed) - len(remaining)
    placed[:] = remaining
    return prefix, cutters, {
        "feature": FEATURE,
        "wall": wall["id"],
        "edge": EDGE,
        "doors": 1,
        "mesh_triangles": {role: len(mesh.faces) for role, mesh in meshes.items()},
        "replaced_wall_m2": aperture.area,
        "prior_modules_removed": removed,
        "source_sha256": SOURCE_HASHES.copy(),
        "plan": "https://digicoll.lib.berkeley.edu/record/265181/files/berkeley_space_plan_v2_2.pdf#page=26",
        "photo": "https://dac.berkeley.edu/wayfinding/campus-buildings/birge-hall",
        "photo_date": "2018-09-07 (EXIF)",
        "opening_station_navd88_m": list(MOUTH),
        "connector_edge_repair": apron_receipt,
        "coverage": "North exterior door and threshold; modeled frame depth and head height",
    }
