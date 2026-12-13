"""Add the photo-observed north entrance facing to the immutable V19 place."""
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from xml.parsers import expat
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns, once
from merge_checked_native import (
    additions, field, folder_body, group_bytes, open_mapping, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "ground-photo-campus-v19-verified"
BASE = once(BUILD)
BASE_HASH = "b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288"
OUTPUT = HERE / "Mulford Hall North Entrance.rbxlx"
NODE = "r02_c01_w24024684_north_entrance_photo"
HOST = "r02_c01_w24024684_0_0_0_building-wall-finish"
SCALE = .28
ALONG = np.array([.9968, 0, -.0795])
ALONG /= np.linalg.norm(ALONG)
UP = np.array([0., 1., 0.])
OUT = np.cross(UP, ALONG)
# Frontal UC photo: aperture edges x=451,728 and y=47,488. The mapped
# double doorway's total width is estimated at 1.75 m from its two leaves.
METERS_PER_PIXEL = 1.75 / 277


def decode(source, row):
    block = ET.fromstring(group_bytes(source, "Geometry", row["key"]))
    payload = base64.b64decode("".join(
        item.findtext("Properties/string[@name='Value']")
        for item in children_by_name(block).values()
    ), validate=True)
    columns = geometry_columns(row, payload)
    return (columns[0].astype(float) + row["center"]) * SCALE, columns


def point(center, px, py, depth):
    return center + METERS_PER_PIXEL * ((px - 589.5) * ALONG + (488 - py) * UP) + depth * OUT


def doorway(center):
    pieces = []

    def box(left, top, right, bottom, back, front, color):
        width = (right - left) * METERS_PER_PIXEL
        height = (bottom - top) * METERS_PER_PIXEL
        solid = trimesh.creation.box([width, height, front - back])
        solid.vertices = solid.vertices @ np.array([ALONG, UP, OUT])
        solid.vertices += point(center, (left + right)/2, (top + bottom)/2, (back + front)/2)
        if solid.volume < 0:
            solid.invert()
        pieces.append((solid, [*color, 255]))

    shadow = (77, 73, 63)
    metal = (211, 213, 211)
    panel = (170, 176, 179)
    glass = (53, 69, 78)
    box(451, 47, 728, 488, -.025, .023, shadow)
    box(464, 75, 714, 488, .014, .043, metal)
    for left, right in ((478, 526), (533, 580), (588, 645), (652, 699)):
        box(left, 93, right, 153, .035, .049, glass)
    for left, right in ((471, 585), (591, 706)):
        box(left, 171, right, 486, .036, .057, metal)
    box(585, 171, 591, 486, .042, .059, shadow)
    for left, right in ((490, 526), (532, 568), (608, 645), (652, 686)):
        for top, bottom in ((193, 261), (269, 340)):
            box(left, top, right, bottom, .050, .063, glass)
    for left, right in ((490, 570), (608, 688)):
        box(left, 358, right, 447, .050, .061, panel)
    for left, right in ((568, 583), (593, 608)):
        box(left, 349, right, 355, .054, .088, (85, 88, 86))
    mesh = trimesh.util.concatenate([solid for solid, _ in pieces])
    colors = np.concatenate([np.tile(color, (len(solid.vertices), 1)) for solid, color in pieces])
    return mesh, colors.astype(np.uint8)


def surface_depths(triangles, center):
    shell = trimesh.Trimesh(triangles.reshape(-1, 3),
                            np.arange(triangles.size // 3).reshape(-1, 3), process=False)
    starts = np.array([point(center, x, y, .45)
                       for x in np.linspace(460, 720, 9) for y in np.linspace(55, 478, 7)])
    hits, indices, _ = shell.ray.intersects_location(
        starts, np.tile(-OUT, (len(starts), 1)), multiple_hits=False)
    if len(indices) != len(starts):
        raise ValueError(f"Expected {len(starts)} surface hits, got {len(indices)}")
    return (hits[np.argsort(indices)] - center) @ OUT


def reopen_xml(source, output, edits):
    parser = expat.ParserCreate()
    source_at = output_at = 0
    for start, stop, replacement in sorted([*edits, (len(source), len(source), b"")]):
        for pos in range(source_at, start, 4 << 20):
            before = source[pos:min(start, pos + (4 << 20))]
            after = output[output_at:output_at + len(before)]
            if before != after:
                raise ValueError("Candidate altered bytes outside of the requested splice")
            parser.Parse(after, False)
            output_at += len(after)
        after = output[output_at:output_at + len(replacement)]
        if after != replacement:
            raise ValueError("Candidate splice failed readback")
        parser.Parse(after, False)
        source_at = stop
        output_at += len(after)
    parser.Parse(b"", True)
    if output_at != len(output):
        raise ValueError("Unexpected trailing output")


def build(pending):
    manifest_path = BUILD / "Rebuilt/geometry/manifest.json"
    frame = json.loads(manifest_path.read_text())
    feature = next(row for row in frame["features"] if row["id"] == "w24024684")
    doors = feature["pieces"][0]["mapped_doors"]
    door = next(row for row in doors if row["osm_node"] == 12737847190)
    e, s = door["east_south_m"]
    center = np.array([e, door["threshold_elevation_m"], s]) - frame["assembled_origin_east_up_south_m"]
    with open_mapping(BASE) as source:
        if hashlib.sha256(source).hexdigest() != BASE_HASH:
            raise ValueError("Frozen V19 hash mismatch")
        start, stop, before = field(source, "manifest")
        if before["metersPerStud"] != SCALE or frame["meters_per_stud"] != SCALE:
            raise ValueError("Unexpected native scale")
        host = next(row for row in before["meshes"] if row["node"] == HOST)
        wall, _ = decode(source, host)
        wall_depth = surface_depths(wall, center)
        if abs(wall_depth).max() > .015:
            raise ValueError(f"Expected a planar blank wall at the mapped entrance: {wall_depth}")
        mesh, colors = doorway(center)
        after = deepcopy(before)
        arrays, images = ET.Element("Geometry"), ET.Element("Images")
        bounds = pack_node(np.eye(4), mesh, {"vertex_colors": colors}, np.zeros(3), SCALE,
                           arrays, images, after, NODE, "r02_c01")
        row = after["meshes"][-1]
        row["walkable"] = False
        after["triangles"] += row["faces"]
        if len(bounds) != 1 or len(images) or any(r["key"] == row["key"] for r in before["meshes"]):
            raise ValueError("Unexpected packing or key collision")
        insertion = folder_body(source, "Geometry")
        edits = [(start, stop, serialized(after)), (insertion, insertion, ET.tostring(arrays[0]))]
        write_with_edits(source, pending, edits)
        with open_mapping(pending) as checked:
            reopen_xml(source, checked, edits)
            reopened = field(checked, "manifest")[2]
            patch_hash = hashlib.sha256(checked).hexdigest()
            spec = {"key": "mulford-north-entrance", "baseline": str(BASE), "patch": str(OUTPUT),
                    "patch_sha256": patch_hash, "nodes": f"^{NODE}$"}
            _, incoming, new_images, transfer = additions(
                deepcopy(before), before, reopened, source, source, checked, spec)
            packed, columns = decode(checked, reopened["meshes"][-1])
            error = float(np.max(np.abs(packed - mesh.triangles)))
            if reopened != after or len(incoming) != 1 or new_images or len(transfer) != 1:
                raise ValueError("Unexpected merge or manifest scope")
            if error > 1e-5 or not np.array_equal(columns[3], colors[mesh.faces]):
                raise ValueError("Packed geometry or finishes differ from the authoring mesh")
            facing_depth = surface_depths(packed, center)
            clearance = float(np.min(facing_depth - wall_depth))
            if clearance < .02:
                raise ValueError(f"Facade would occlude the relief: {clearance}")
    photos = {
        "north-reference.jpg": "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-2/buildings-2/Mulford-Access-Entrance.jpg?itok=Aos4aWXu",
        "front-reference.jpg": "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-2/buildings-2/Mulford-Building.jpg?itok=VvxLInJ6",
        "campus-reference.jpg": "https://www.berkeley.edu/wp-content/uploads/2024/04/mulford.jpg",
    }
    return {
        "status": "verified_native_candidate", "changed_features": ["w24024684"],
        "base_path": str(BASE), "base_sha256": BASE_HASH, "candidate_path": str(OUTPUT),
        "candidate_sha256": patch_hash, "merge_spec": spec, "affected_node_names": [NODE],
        "sources": {
            "accessibility": "https://dac.berkeley.edu/wayfinding/campus-buildings/mulford-hall",
            "campus_map": "https://www.berkeley.edu/map/mulford-hall/",
            "osm_footprint": "https://www.openstreetmap.org/way/24024684",
            "osm_accessible_entrance": "https://www.openstreetmap.org/node/12737847190",
            "ground_photographs": {name: {"url": url, "sha256": hashlib.sha256(
                (HERE / name).read_bytes()).hexdigest()} for name, url in photos.items()},
            "world_frame_manifest": str(manifest_path),
            "world_frame_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "assembled_origin_east_up_south_m": frame["assembled_origin_east_up_south_m"],
        },
        "observation_counts": {"ground_photos_reviewed": 3, "direct_door_photo": 1,
            "context_photos": 2, "mapped_entrance_controls": 1, "wall_probes": len(wall_depth),
            "door_leaves": 2, "leaf_glass_panes": 8, "transom_glass_panes": 4,
            "lower_panels": 2, "handles": 2},
        "before": {"target_node": None, "wall_node": HOST, "wall_triangles": host["faces"],
            "local_plane_depth_range_m": [float(wall_depth.min()), float(wall_depth.max())],
            "description": "Continuous V19 rendered wall across all 63 entrance probes. Existing 48-face mapped door is at the separate west entrance."},
        "after": {"target_node": NODE, "triangles_added": row["faces"], "threshold_native_m": center.tolist(),
            "opening_width_m": 1.75, "opening_height_m": 441 * METERS_PER_PIXEL,
            "bounds_native_m": mesh.bounds.tolist(),
            "description": "Recessed-looking surround, two eight-lite-in-total glazed leaves, four-lite transom, two lower panels and two handles in static vertex-colored geometry."},
        "verification": {"merge_transfer": transfer, "xml_reopened": True,
            "outside_splices_byte_identical": True, "packed_vertex_colors_match": True,
            "maximum_packed_coordinate_error_m": error,
            "minimum_relief_clearance_above_wall_m": clearance,
            "candidate_geometry_probes": len(facing_depth)},
        "limitations": [
            "Only one frontal photo resolves the door. Its opening proportions are photo-derived and the 1.75 m total width is estimated.",
            "The V19 manifest provides the OSM threshold station and terrain-derived elevation. There is no door-specific surveyed dimension.",
            "The apparent recess uses shallow relief on the exterior; the wall, collision, and walkway remain V19. The door is static, with opaque glazing.",
            "Compact hardware and lamp were omitted. Validation was offline without a Studio render.",
        ],
    }


if __name__ == "__main__":
    pending = OUTPUT.with_suffix(".pending")
    if OUTPUT.exists() or pending.exists():
        raise FileExistsError("Expected a new place")
    try:
        report = build(pending)
        pending.rename(OUTPUT)
        (HERE / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["verification"], indent=2))
    finally:
        pending.unlink(missing_ok=True)
