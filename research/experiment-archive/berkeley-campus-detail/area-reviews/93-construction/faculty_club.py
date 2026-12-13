"""Replay the photo-matched south entrance of Berkeley's Women's Faculty Club."""

from base64 import b64decode
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners


FEATURE = "w24025450"
HOST = "r02_c07_w24025450_0_0_0_building"
ORIGIN = [783.0683062573597, 57.0, 405.1282866519269]
SCALE = 0.28
ANCHOR = [279.4322812579709, 43.70, -25.17117]
PHOTO = "https://commons.wikimedia.org/wiki/File:Women%27s_Faculty_Club_-_UC_Berkeley.jpg"
PLACEMENT = {
    "id": "facade-w24025450-0-7-4-0", "kit": "Inset-GlassEntry",
    "wall": "w24025450-0-7", "feature": FEATURE,
    "xyz": [279.4322812579709, 44.930606079101565, -25.11617425843434],
    "along": [-0.9999991379573036, 0.0013130440394799713],
    "widthScale": 0.7957006333720967, "heightScale": 1.0, "depthScale": 0.87,
    "approachWay": "w1317495207", "tile": "r02_c07",
}
PAINT = (226, 224, 209)
TRIM = (237, 233, 220)
BRICK = (119, 64, 47)
STONE = (164, 156, 139)
DOOR = (41, 59, 46)
GLASS = (52, 56, 53)
IRON = (51, 50, 47)


def box(lo, hi, rgb):
    low, high = np.asarray(lo), np.asarray(hi)
    matrix = np.eye(4)
    matrix[:3, 3] = (low + high) / 2
    return trimesh.creation.box(extents=high - low, transform=matrix), rgb


def turned(x, z, profile, rgb, sections=12):
    profile = np.asarray(profile, dtype=float)
    closed = np.vstack(([0, profile[0, 1]], profile, [0, profile[-1, 1]]))
    mesh = trimesh.creation.revolve(closed, sections=sections)
    mesh.vertices = mesh.vertices[:, [0, 2, 1]] + [x, 0, z]
    mesh.invert()
    return mesh, rgb


def south_entry():
    """Local coordinates in meters, with positive z extending toward the south approach."""
    landing = [
        box((-1.48, -0.20, -0.03), (1.48, 0.50, 1.15), BRICK),
        box((-0.90, -0.17, 1.15), (0.90, 0.33, 1.41), BRICK),
        box((-0.90, -0.17, 1.41), (0.90, 0.16, 1.67), BRICK),
    ]
    porch = [
        box((-1.33, 0.50, -0.035), (-0.55, 3.54, 0.11), PAINT),
        box((0.55, 0.50, -0.035), (1.33, 3.54, 0.11), PAINT),
        box((-0.55, 2.80, -0.035), (0.55, 3.54, 0.11), PAINT),
        box((-0.55, 0.50, -0.085), (0.55, 2.80, 0.008), DOOR),
        box((-0.66, 0.50, 0.02), (-0.49, 2.83, 0.17), TRIM),
        box((0.49, 0.50, 0.02), (0.66, 2.83, 0.17), TRIM),
        box((-0.66, 2.66, 0.02), (0.66, 2.83, 0.17), TRIM),
        box((-1.39, 3.53, -0.05), (1.39, 3.68, 1.22), TRIM),
        box((-1.37, 3.68, -0.05), (1.37, 4.11, 1.19), PAINT),
        box((-1.58, 4.11, -0.05), (1.58, 4.23, 1.37), TRIM),
        box((-1.39, 4.23, 1.02), (1.39, 4.31, 1.22), PAINT),
        box((-1.39, 4.95, 1.02), (1.39, 5.04, 1.22), TRIM),
        box((-0.41, 0.71, 0.008), (0.41, 2.53, 0.019), GLASS),
    ]
    for x in (-1.15, 1.15):
        porch.extend([
            box((x - 0.22, 0.50, 0.68), (x + 0.22, 0.58, 1.12), STONE),
            turned(x, 0.90, [
                (0.21, 0.58), (0.21, 0.65), (0.177, 0.70), (0.177, 0.78),
                (0.15, 0.83), (0.12, 3.38), (0.15, 3.41), (0.17, 3.45),
                (0.17, 3.49), (0.20, 3.50), (0.20, 3.55),
            ], PAINT, sections=20),
        ])
    for x in (-1.24, 1.24):
        porch.append(box((x - 0.15, 4.30, 1.00), (x + 0.15, 4.96, 1.24), PAINT))
    for x in np.linspace(-1.01, 1.01, 13):
        porch.append(turned(x, 1.11, [
            (0.043, 4.30), (0.043, 4.42), (0.027, 4.47),
            (0.047, 4.59), (0.037, 4.69), (0.024, 4.79),
            (0.033, 4.91), (0.033, 4.96),
        ], TRIM, sections=8))
    for y in (1.00, 1.28, 1.56, 1.84, 2.12, 2.40):
        porch.append(box((-0.42, y, 0.02), (0.42, y + 0.025, 0.037), DOOR))
    porch.append(box((-0.015, 0.71, 0.02), (0.015, 2.53, 0.037), DOOR))
    porch.extend([
        box((-0.43, 0.70, 0.019), (-0.408, 2.54, 0.034), IRON),
        box((0.408, 0.70, 0.019), (0.43, 2.54, 0.034), IRON),
    ])
    return (("Porch-and-door", porch, False), ("Brick-entry-steps", landing, True))


def pack_mesh(suffix, pieces, walkable, key):
    positions = np.concatenate([mesh.vertices[mesh.faces] for mesh, _ in pieces])
    normals = np.concatenate([np.repeat(mesh.face_normals[:, None, :], 3, axis=1)
                              for mesh, _ in pieces])
    colors = np.concatenate([np.broadcast_to((*rgb, 255), (len(mesh.faces), 3, 4))
                             for mesh, rgb in pieces])
    # The existing facade alignment is 0.075 degrees off the east axis.
    tangent = np.array([0.9999991379573036, 0, -0.0013130440394799713])
    outward = np.array([0.0013130440394799713, 0, 0.9999991379573036])
    rotation = np.stack((tangent, [0, 1, 0], outward))
    positions = (positions @ rotation + ANCHOR) / SCALE
    center = (positions.min(axis=(0, 1)) + positions.max(axis=(0, 1))) / 2
    data, counts = pack_corners([
        (positions - center, "<f4"), (normals @ rotation, "<f4"),
        (np.zeros((*positions.shape[:2], 2)), "<f4"), (colors, "u1"),
    ])
    info = dict(node=f"{HOST}-{suffix}", tile=None, chunk=1, key=key,
                center=center.tolist(), counts=counts, faces=len(positions),
                maps={}, doubleSided=False, walkable=walkable)
    return info, data


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def value(item):
    return item.find('Properties/string[@name="Value"]')


def native_blob(folder):
    return b64decode("".join(value(part).text for _, part in sorted(children_by_name(folder).items())),
                     validate=True)


def remove_stock_entry(payload):
    sources = [payload["LocalFacadePlacements"]]
    if "FacadeBatches" in payload:
        sources.extend(children_by_name(payload["FacadeBatches"]).values())
    matches = 0
    for source in sources:
        field = value(source)
        config = json.loads(field.text)
        rows = config["modules"] if isinstance(config, dict) else config
        entries = [row for row in rows if row["id"] == PLACEMENT["id"]]
        if not entries:
            continue
        if entries != [PLACEMENT]:
            raise ValueError("Faculty Club stock entry placement changed")
        rows.remove(PLACEMENT)
        field.text = json.dumps(config, separators=(",", ":"), allow_nan=False)
        matches += 1
    if matches != 1:
        raise ValueError("Expected exactly one Faculty Club stock entry")


def publish(place, conversion, tree, metadata, original):
    with TemporaryDirectory(prefix=".faculty-club-", dir=place.parent) as scratch:
        staged_place = Path(scratch) / place.name
        staged_conversion = Path(scratch) / conversion.name
        backup = Path(scratch) / "original-conversion.json"
        tree.write(staged_place, encoding="utf-8", xml_declaration=True)
        staged_conversion.write_text(json.dumps({"place": place.name, **metadata},
                                               indent=2, allow_nan=False) + "\n")
        backup.write_bytes(original)
        digest = checksum(staged_place)
        os.replace(staged_conversion, conversion)
        try:
            os.replace(staged_place, place)
        except OSError:
            os.replace(backup, conversion)
            raise
    return digest


def replay_faculty_club(place, geometry_manifest):
    """Apply only the porch meshes and exact stock entry removal to a compatible place."""
    place = Path(place)
    if (geometry_manifest["assembled_origin_east_up_south_m"] != ORIGIN
            or geometry_manifest["meters_per_stud"] != SCALE):
        raise ValueError("Faculty Club coordinate frame differs from the reviewed assembly")
    conversion = place.with_name("conversion.json")
    original = conversion.read_bytes()
    source_digest = checksum(place)
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())["ReplicatedStorage"]
    payload = children_by_name(children_by_name(storage)["WorldbloxPreview"])
    manifest = value(payload["manifest"])
    metadata = json.loads(manifest.text)
    if json.loads(original) != {"place": place.name, **metadata} or metadata["metersPerStud"] != SCALE:
        raise ValueError("Faculty Club conversion sidecar is out of sync")
    geometry = payload["Geometry"]
    arrays = children_by_name(geometry)
    nodes = {entry["node"] for entry in metadata["meshes"]}
    wall, = [entry for entry in metadata["meshes"] if entry["node"] == HOST + "-wall-finish"]
    collision, = [entry for entry in metadata["meshes"] if entry["node"] == "Collision-" + HOST]
    host_digests = {
        entry["node"]: sha256(native_blob(arrays[entry["key"]])).hexdigest()
        for entry in (wall, collision)
    }
    if host_digests != HOST_DIGESTS:
        raise ValueError("Faculty Club wall or collision has changed since the porch fit")
    remove_stock_entry(payload)
    added = {}
    offset = len(metadata["meshes"])
    for suffix, pieces, walkable in south_entry():
        while f"mesh_{offset:05}" in arrays:
            offset += 1
        info, data = pack_mesh(suffix, pieces, walkable, f"mesh_{offset:05}")
        if info["node"] in nodes:
            raise ValueError("Faculty Club porch already exists")
        columns = geometry_columns(info, data)
        points = columns[0]
        lower, upper = np.asarray(metadata["bounds"])
        global_points = points + info["center"]
        if (not 0 < info["faces"] <= 20_000
                or not all(np.isfinite(column).all() for column in columns)
                or (global_points < lower).any() or (global_points > upper).any()):
            raise ValueError("Invalid Faculty Club mesh native extent or attributes")
        if (np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]),
                           axis=1) < 1e-8).any():
            raise ValueError("Degenerate Faculty Club porch triangles")
        put_bytes(geometry, info["key"], data)
        metadata["meshes"].append(info)
        added[info["node"]] = info["faces"]
        offset += 1
    metadata["triangles"] = sum(row["faces"] for row in metadata["meshes"])
    manifest.text = json.dumps(metadata, separators=(",", ":"), allow_nan=False)
    return {
        "feature": FEATURE, "entrance_node": "n5081960524", "approach_way": "w1317495207",
        "wall": PLACEMENT["wall"], "input_place_sha256": source_digest,
        "place_sha256": publish(place, conversion, tree, metadata, original),
        "added_native_nodes": added, "suppressed_stock_ids": [PLACEMENT["id"]],
        "preserved_host_sha256": host_digests,
        "measurements_m": {"anchor_assembled_east_up_south": ANCHOR, "entry_clear_width": 0.98,
                           "entry_clear_height": 2.16, "porch_max_width": 3.16,
                           "wall_to_outer_tread": 1.67, "landing_rise": 0.50,
                           "porch_height_above_approach": 5.04},
        "sources": [{"photo": PHOTO, "cached_file": "photo-reference/commons-d96bf981823e93.jpg"},
                    {"osm_cached_survey": ".cache/osm/a34cccfeb0fa9cfd8466a8b1.json"},
                    {"ground": "v11 native r02_c07_ground, sampled along the mapped approach"}],
        "limits": "Porch dimensions estimated from one frontal photograph, a nominal door scale, "
                  "and the mapped approach depth. Closed door; no interior or side facade edits.",
    }


HOST_DIGESTS = {
    "Collision-" + HOST: "986f4df563fcbcd83121ac86fa54b5e58ad46623232810b685f7abebefe2c4eb",
    HOST + "-wall-finish": "9dd46ca3a15eeac2670e9c79f6664f9ebfb54cc70f01d8a498d0f35229063ded",
}
