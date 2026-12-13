"""Replace the stock Mulford north double door in a packed Berkeley place."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node

FEATURE = "w24024684"
EDGE = "w24024684-e0009"
HOST = "r02_c01_w24024684_0_1_0_mapped_doors"
NODE = "Mulford-North-Accessible-Entrance"
ORIGIN = np.array([783.0683062573597, 57.0, 405.1282866519269])
START = np.array([183.31717034673503, 289.57238001246134])
ALONG = np.array([0.9968117170905513, -0.07978972785382026])
OUTWARD = np.array([-0.07978972785382026, -0.9968117170905513])
SCALE = 0.28
STATION = 8.969
WIDTH = 1.32
SILL = 73.965
HEIGHT = 2.16
PHOTO = "accessibility-photos/027114c044cfb88959.jpg"


def _project(points):
    horizontal = points[..., [0, 2]] - START
    return np.stack([horizontal @ ALONG, points[..., 1], horizontal @ OUTWARD], axis=-1)


def _entrance_mesh():
    # Local coordinates are width, height, outward projection in metres.
    # Ratios follow the frontal photo; the absolute fit uses the mapped entrance and survey grade.
    silver = [170, 173, 170, 255]
    leaf = [150, 154, 153, 255]
    glass = [59, 73, 80, 255]
    mortar = [132, 123, 104, 255]
    sill = [112, 108, 100, 255]
    steel = [112, 116, 116, 255]
    parts = []
    colors = []

    def block(x0, x1, y0, y1, d0, d1, color):
        low, high = np.array([x0, y0, d0]), np.array([x1, y1, d1])
        mesh = trimesh.creation.box(extents=high - low)
        mesh.apply_translation((low + high) / 2)
        parts.append(mesh)
        colors.extend([color] * len(mesh.vertices))

    # Recess liner seats into the wall; the closed doors sit behind its outer lip.
    block(-.66, -.60, 0, 2.16, -.025, .117, mortar)
    block(.60, .66, 0, 2.16, -.025, .117, mortar)
    block(-.60, .60, 2.08, 2.16, -.025, .117, mortar)
    block(-.66, .66, -.125, 0, -.025, .28, sill)
    block(-.60, .60, .006, 2.08, -.016, .032, glass)
    for x0, x1 in [(-.60, -.548), (-.027, .027), (.548, .60)]:
        block(x0, x1, .006, 2.08, .032, .069, silver)
    for y0, y1 in [(.006, .05), (.71, .765), (1.545, 1.612), (2.035, 2.08)]:
        block(-.548, .548, y0, y1, .032, .065, silver)
    for x0, x1 in [(-.548, -.027), (.027, .548)]:
        block(x0, x1, .05, .71, .032, .060, leaf)
        center = (x0 + x1) / 2
        block(center - .018, center + .018, .765, 1.545, .032, .062, silver)
        block(x0, x1, 1.126, 1.158, .032, .062, silver)
        block(center - .014, center + .014, 1.612, 2.035, .032, .060, silver)
    for x0, x1 in [(-.105, -.074), (.074, .105)]:
        block(x0, x1, .72, .91, .059, .104, steel)

    mesh = trimesh.util.concatenate(parts)
    local = mesh.vertices.copy()
    mesh.vertices[:, [0, 2]] = START + (local[:, :1] + STATION) * ALONG + local[:, 2:] * OUTWARD
    mesh.vertices[:, 1] = local[:, 1] + SILL
    mesh.vertices -= ORIGIN
    # The survey frame puts north on the negative south axis.
    mesh.invert()
    return mesh, np.asarray(colors, dtype=np.uint8)


def replay_mulford_entrance(place, geometry_manifest):
    """Apply to an existing packed place and its conversion.json sidecar."""
    place = Path(place)
    if geometry_manifest["meters_per_stud"] != SCALE or not np.allclose(
        geometry_manifest["assembled_origin_east_up_south_m"], ORIGIN, atol=1e-7, rtol=0
    ):
        raise ValueError("Mulford entrance requires the original Berkeley assembly and scale")

    conversion = place.with_name("conversion.json")
    original = conversion.read_bytes()
    tree = ET.parse(place)
    root = children_by_name(tree.getroot())
    storage = children_by_name(root["ReplicatedStorage"])
    payload = children_by_name(storage["WorldbloxPreview"])
    value = _value(payload["manifest"])
    metadata = json.loads(value.text)
    if json.loads(original) != {"place": place.name, **metadata} or metadata["metersPerStud"] != SCALE:
        raise ValueError("Mulford place and conversion sidecar do not match")
    if any(info["node"] == NODE for info in metadata["meshes"]):
        raise ValueError("Mulford entrance is already installed")

    arrays = payload["Geometry"]
    array_items = children_by_name(arrays)
    old, = (info for info in metadata["meshes"] if info["node"] == HOST)
    group = array_items[old["key"]]
    columns = geometry_columns(old, _native_blob(group))
    points = _project((columns[0] + old["center"]) * SCALE + ORIGIN)
    north = ((abs(points[..., 0] - STATION) < .56) & (abs(points[..., 2]) < .17)).all(axis=1)
    if old["faces"] != 96 or north.sum() != 48 or not np.allclose(
        [points[north, :, 1].min(), points[north, :, 1].max()], [73.929, 76.099], atol=.002
    ):
        raise ValueError("The stock Mulford north door has moved or changed")
    packed, counts = pack_corners([(column[~north], dtype) for column, dtype in
                                   zip(columns, ("<f4", "<f4", "<f4", "u1"), strict=True)])

    mesh, colors = _entrance_mesh()
    triangles = np.asarray(mesh.triangles)
    if not mesh.is_watertight or mesh.volume <= 0 or np.any(mesh.area_faces <= 1e-8):
        raise ValueError("The new Mulford entrance has invalid faces")
    bounds = _project(triangles + ORIGIN).reshape(-1, 3)
    if not np.allclose(bounds.min(axis=0), [STATION - WIDTH / 2, SILL - .125, -.025], atol=1e-6):
        raise ValueError("The new Mulford threshold or wall attachment moved")
    arrays.remove(group)
    put_bytes(arrays, old["key"], packed)
    old.update(counts=counts, faces=int((~north).sum()))
    pack_node(np.eye(4), mesh, {"vertex_colors": colors}, np.zeros(3), SCALE,
              arrays, payload["Images"], metadata, NODE, None)
    metadata["meshes"][-1]["walkable"] = False
    metadata["triangles"] = sum(info["faces"] for info in metadata["meshes"])
    value.text = json.dumps(metadata, separators=(",", ":"), allow_nan=False)
    return _publish(place, tree, metadata, conversion, original)
