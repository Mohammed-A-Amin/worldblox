"""Replay the photo-guided Anthony Hall entrance eave onto a packed campus copy."""

import json
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from trimesh.creation import box

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _placement_edits, _publish, _value, _verify_mesh
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

FEATURE = "w24025030"
TILE = "r03_c05"
HOST = f"{TILE}_{FEATURE}_0_0_0_building"
WALL_SHA = "f75fafb04edd39089d442298df0359e759c8947f7c06f8acb69586e0d7fe0856"
ORIGIN = np.array([783.0683062573597, 57.0, 405.1282866519269])
SCALE = 0.28
DOOR = f"facade-{FEATURE}-0-10-1-0"
CORNICE = f"cornice-{FEATURE}-0-10-1"
SOURCE_PHOTO = "https://www.berkeley.edu/wp-content/uploads/2024/04/anthony.jpg"
WIDTH = 3.40
PROJECTION = 1.05
FRONT_HEIGHT = 92.03
SLOPE = 0.16
POST_EMBED = 0.14


def prism(low, high, sloped=False):
    shape = box(bounds=np.asarray([low, high]))
    vertices = shape.vertices.copy()
    if sloped:
        vertices[:, 1] += SLOPE * (PROJECTION - vertices[:, 2])
    # The facade frame's outward axis reverses local handedness.
    return vertices[shape.faces[:, ::-1]]


def ground_at(terrain, site, bounds):
    west, north, east, south = bounds
    x, z = (site - [west, north]) / [east - west, south - north] * 32
    i, j = int(x), int(z)
    u, v = x - i, z - j
    return float((1-v)*((1-u)*terrain[j,i] + u*terrain[j,i+1])
                 + v*((1-u)*terrain[j+1,i] + u*terrain[j+1,i+1]))


def pack(name, key, local, color, wall, along, outward):
    world = np.empty_like(local)
    world[:, :, [0, 2]] = wall + local[:, :, :1] * along + local[:, :, 2:] * outward
    world[:, :, 1] = local[:, :, 1]
    studs = (world - ORIGIN) / SCALE
    center = (studs.min((0, 1)) + studs.max((0, 1))) / 2
    normals = np.cross(studs[:, 1] - studs[:, 0], studs[:, 2] - studs[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    blob, counts = pack_corners([
        (studs - center, "<f4"), (np.repeat(normals[:, None, :], 3, axis=1), "<f4"),
        (np.zeros(studs.shape[:2] + (2,)), "<f4"),
        (np.broadcast_to([*color, 255], studs.shape[:2] + (4,)), "u1"),
    ])
    info = dict(node=HOST + name, key=key, center=center.tolist(), counts=counts,
                faces=len(studs), chunk=1, tile=None, maps={}, walkable=False,
                doubleSided=False, collisionProxy=False)
    return info, blob


def replay_anthony_entrance(place, geometry_manifest, evidence_dir=None):
    """Apply to a disposable integration copy using the frozen local evidence JSON."""
    place = Path(place)
    evidence_dir = Path(evidence_dir or Path(__file__).parent)
    spec = json.loads((evidence_dir / "anthony-input.json").read_text())
    tile, = [row for row in geometry_manifest["tiles"] if row["id"] == TILE]
    if (geometry_manifest["meters_per_stud"] != SCALE
            or geometry_manifest["assembled_origin_east_up_south_m"] != ORIGIN.tolist()
            or tile["translation_in_assembled_m"] != spec["tile_translation"]):
        raise ValueError("Anthony Hall requires the original campus coordinates")
    conversion = place.with_name("conversion.json")
    before = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())["ReplicatedStorage"]
    payload = children_by_name(children_by_name(storage)["WorldbloxPreview"])
    manifest = _value(payload["manifest"])
    metadata = json.loads(manifest.text)
    if metadata["metersPerStud"] != SCALE or json.loads(before) != {"place": place.name, **metadata}:
        raise ValueError("Native Anthony Hall sidecar or scale mismatch")
    geometry = payload["Geometry"]
    arrays = children_by_name(geometry)
    wall, = [row for row in metadata["meshes"] if row["node"] == HOST + "-wall-finish"]
    if sha256(_native_blob(arrays[wall["key"]])).hexdigest() != WALL_SHA:
        raise ValueError("The Anthony Hall wall geometry differs from the surveyed host")
    frozen = spec["placements"]
    edits = _placement_edits(payload, frozen)
    door = frozen[DOOR]
    # Keep the mapped door and replace only the stock band centered on its bay.
    for value, rows in edits:
        old = json.loads(value.text)
        retained = [row for row in (old["modules"] if isinstance(old, dict) else old) if row["id"] != CORNICE]
        if isinstance(old, dict):
            old["modules"] = retained
        value.text = json.dumps(old if isinstance(old, dict) else retained, separators=(",", ":"))

    wall_site = np.asarray(spec["wall_anchor_east_south_m"])
    along = np.asarray(door["along"])
    outward = along[::-1] * [1, -1]
    half = WIDTH / 2
    support_top = FRONT_HEIGHT - 0.22 + SLOPE * 0.25
    posts = [prism([x-.115, grade-POST_EMBED, .70], [x+.115, support_top, .93])
             for x, grade in zip((-1.40, 1.40), spec["post_ground_m"], strict=True)]
    pieces = [
        ("-historic-entry-low-roof", prism([-half, FRONT_HEIGHT-.15, -.20],
                                            [half, FRONT_HEIGHT, PROJECTION], sloped=True), (137, 81, 62)),
        ("-historic-entry-timber-edge", prism([-half, FRONT_HEIGHT-.30, .69],
                                               [half, FRONT_HEIGHT-.12, PROJECTION], sloped=True), (69, 48, 36)),
        ("-historic-entry-square-posts", np.concatenate(posts), (189, 179, 152)),
    ]
    if {HOST + suffix for suffix, _, _ in pieces} & {row["node"] for row in metadata["meshes"]}:
        raise ValueError("Anthony Hall entrance patch is already present")
    additions = {}
    index = len(metadata["meshes"])
    for suffix, triangles, color in pieces:
        while f"mesh_{index:05}" in arrays:
            index += 1
        info, blob = pack(suffix, f"mesh_{index:05}", triangles, color, wall_site, along, outward)
        _verify_mesh(info, blob, metadata)
        metadata["meshes"].append(info)
        put_bytes(geometry, info["key"], blob)
        additions[info["node"]] = info["faces"]
        index += 1
    metadata["triangles"] = sum(row["faces"] for row in metadata["meshes"])
    manifest.text = json.dumps(metadata, separators=(",", ":"), allow_nan=False)
    return dict(feature=FEATURE, wall=door["wall"], retained_door=DOOR, removed_stock_id=CORNICE,
                added_meshes=additions, place_sha256=_publish(place, tree, metadata, conversion, before))
