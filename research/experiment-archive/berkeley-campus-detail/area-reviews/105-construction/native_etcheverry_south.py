"""Replay photo-registered Etcheverry south balcony bays into a v11-compatible place."""

import base64
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns
from worldblox.studio_preview import pack_node

FEATURE = "w24024292"
WALL = "w24024292-0-5"
EDGE = "w24024292-e0004"
HOST = "r00_c04_w24024292_0_0_0_building"
TILE = "r00_c04"
ORIGIN = np.array([783.0683062573597, 57.0, 405.1282866519269])
START = np.array([693.2002199640114, 5.583000772001088]) - ORIGIN[[0, 2]]
ALONG = np.array([-0.9870335922688944, 0.16051382411730725])
OUT = np.array([0.16051382411730725, 0.9870335922688944])
LENGTH = 14.244738519637403
LEVELS = (49.1, 53.65, 58.2, 62.75)
CONCRETE = (148, 139, 121, 255)
RAIL = (95, 80, 66, 255)
FRAME = (60, 57, 49, 255)
PLACE_VALUE = 'Properties/string[@name="Value"]'
PHOTOS = [
    "photo-reference/17e3610245c69379.jpg",
    "accessibility-photos/8b075340d5df448601.jpg",
    "accessibility-photos/26ae4ace9916cecfb7.jpg",
]


def sample_ground(posts, along, depth):
    east, south = START + ALONG * along + OUT * depth + ORIGIN[[0, 2]]
    col, row = (np.array([east - 573.44, south]) / 4.48)
    i, j = int(col), int(row)
    fx, fz = col - i, row - j
    return float(np.array([1-fz, fz]) @ posts[j:j+2, i:i+2] @ np.array([1-fx, fx]) - ORIGIN[1])


def mesh_boxes(specs):
    boxes = []
    for along, height, depth, color in specs:
        limits = np.array([along, height, depth])
        middle = limits.mean(axis=1)
        box = trimesh.creation.box(extents=np.diff(limits).ravel())
        x, _, z = box.vertices.T.copy()
        box.vertices[:, [0, 2]] = (
            START + (x + middle[0])[:, None] * ALONG + (z + middle[2])[:, None] * OUT
        )
        box.vertices[:, 1] += middle[1]
        # The local along/up/out frame has negative determinant.
        box.faces = box.faces[:, ::-1]
        box.visual.vertex_colors = color
        boxes.append(box)
    mesh = trimesh.util.concatenate(boxes)
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError("Etcheverry balcony relief must comprise closed, outward-oriented solids")
    return mesh


def balcony(y, depth=1.55):
    yield (0.15, 14.07), (y-0.27, y), (-0.06, depth), CONCRETE
    for center in (2.1, 12.1):
        yield (center-0.19, center+0.19), (y-0.54, y-0.12), (-0.06, depth+0.06), CONCRETE
    for s in (0.24, 3.7, 7.1, 10.55, 13.98):
        yield (s-0.034, s+0.034), (y-0.035, y+0.9), (depth-0.14, depth-0.07), FRAME
    for h in (0.34, 0.78):
        yield (0.2, 14.02), (y+h, y+h+0.12), (depth-0.18, depth-0.035), RAIL
    for start in (0.2, 13.92):
        yield (start, start+0.10), (y+0.78, y+0.90), (0.02, depth-0.08), RAIL


def replay_etcheverry_south(place, geometry_dir):
    """Apply native south-wall relief and remove the superseded belt course."""
    place, geometry_dir = Path(place), Path(geometry_dir)
    manifest = json.loads((geometry_dir / "manifest.json").read_text())
    if not np.allclose(manifest["assembled_origin_east_up_south_m"], ORIGIN, atol=1e-8, rtol=0):
        raise ValueError("Unexpected Etcheverry assembly origin")
    terrain = np.load(geometry_dir / "terrain" / (TILE + ".npy"), allow_pickle=False)
    if terrain.shape != (33, 33):
        raise ValueError("Unexpected Etcheverry ground grid")
    tree = ET.parse(place)
    root = children_by_name(tree.getroot())
    storage = children_by_name(root["ReplicatedStorage"])
    payload = children_by_name(storage["WorldbloxPreview"])
    value = payload["manifest"].find(PLACE_VALUE)
    metadata = json.loads(value.text)
    conversion = place.with_name("conversion.json")
    original_conversion = conversion.read_bytes()
    if metadata["metersPerStud"] != 0.28 or json.loads(original_conversion) != {"place": place.name, **metadata}:
        raise ValueError("Unexpected Etcheverry native package or conversion sidecar")
    host, = (row for row in metadata["meshes"] if row["node"] == HOST + "-wall-finish")
    arrays = children_by_name(payload["Geometry"])
    wall_blob = base64.b64decode("".join(
        chunk.findtext(PLACE_VALUE) for _, chunk in sorted(children_by_name(arrays[host["key"]]).items())
    ), validate=True)
    wall_points = (geometry_columns(host, wall_blob)[0] + host["center"]) * 0.28
    trace = wall_points[..., [0, 2]] - START
    s = trace @ ALONG
    n = trace @ OUT
    if not np.any((s > 0.05) & (s < LENGTH-0.05) & (abs(n) < 0.001)):
        raise ValueError("Etcheverry south wall is missing from the expected plane")

    # Lowest deck is the photo-visible canopy over the entrance. Piers flank the entry.
    ground = {s: sample_ground(terrain, s, 0.25) for s in (2.1, 12.1)}
    if not all(45.1 < y < 48.8 for y in ground.values()):
        raise ValueError(f"Etcheverry piers do not meet the predicted exterior grade: {ground}")
    entrance = list(balcony(LEVELS[0]))
    for s, y in ground.items():
        entrance.append(((s-0.28, s+0.28), (y-0.18, LEVELS[0]-0.21), (-0.04, 0.55), CONCRETE))
    entrance.append(((0.9, 13.3), (52.13, 52.47), (-0.035, 0.12), CONCRETE))
    additions = {
        "Etcheverry-South-Entrance-Canopy": entrance,
        "Etcheverry-South-Balcony-Bays": [box for y in LEVELS[1:] for box in balcony(y)],
    }
    if set(additions) & {row["node"] for row in metadata["meshes"]}:
        raise ValueError("Etcheverry south native relief is already installed")

    # The first story stripe follows the position of the superseded stock belt course.
    suppress = {f"trim-{WALL}-floor-band"}
    removed = set()
    for batch in children_by_name(payload["FacadeBatches"]).values():
        entry = batch.find(PLACE_VALUE)
        rows = json.loads(entry.text)
        keep = []
        for row in rows:
            if row["id"] in suppress:
                if row["id"] in removed or row["wall"] != WALL or row["kit"] != "BeltCourse":
                    raise ValueError("Etcheverry stock belt-course placement changed")
                removed.add(row["id"])
            else:
                keep.append(row)
        if len(keep) != len(rows):
            entry.text = json.dumps(keep, separators=(",", ":"), allow_nan=False)
    if removed != suppress:
        raise ValueError("Etcheverry stock belt-course placements missing")

    added = {"meshes": [{} for _ in metadata["meshes"]]}
    bounds_low, bounds_high = np.asarray(metadata["bounds"])
    for node, specs in additions.items():
        mesh = mesh_boxes(specs)
        for low, high in pack_node(
            np.eye(4), mesh, {"vertex_colors": mesh.visual.vertex_colors}, np.zeros(3), 0.28,
            payload["Geometry"], payload["Images"], added, node, None,
        ):
            if np.any(low < bounds_low) or np.any(high > bounds_high):
                raise ValueError(f"Etcheverry mesh falls outside native package bounds: {node}")
    new_rows = added["meshes"][len(metadata["meshes"]):]
    metadata["meshes"].extend({**row, "walkable": False} for row in new_rows)
    metadata["triangles"] += sum(row["faces"] for row in new_rows)
    value.text = json.dumps(metadata, separators=(",", ":"), allow_nan=False)
    with TemporaryDirectory(prefix=".etcheverry-", dir=place.parent) as scratch:
        staged = Path(scratch) / place.name
        staged_conversion = Path(scratch) / conversion.name
        tree.write(staged, encoding="utf-8", xml_declaration=True)
        staged_conversion.write_text(json.dumps({"place": place.name, **metadata}, indent=2) + "\n")
        with staged.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        staged_conversion.replace(conversion)
        try:
            staged.replace(place)
        except OSError:
            conversion.write_bytes(original_conversion)
            raise
    return {
        "feature": FEATURE, "procedural_wall": WALL, "survey_edge": EDGE,
        "source_photos": PHOTOS, "mesh_triangles": {row["node"]: row["faces"] for row in new_rows},
        "wall_finish_sha256": hashlib.sha256(wall_blob).hexdigest(),
        "removed_procedural_children": sorted(removed), "place_sha256": digest,
        "measurements_m": {
            "assembled_wall_start_east_south": START.tolist(), "survey_edge_length": LENGTH,
            "deck_width": 13.92, "deck_projection": 1.55, "deck_levels_assembled_up": LEVELS,
            "pier_ground_assembled_up": ground,
        },
        "limits": "Footprint and grade from cached survey artifacts. Deck elevations, projection, and pier widths are photo estimates. Original entry glazing and collision retained.",
    }
