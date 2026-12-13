"""Add the photographed Blum Hall accessibility hardware to the frozen V19 place."""
from copy import deepcopy
from hashlib import file_digest
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns
from merge_checked_native import (
    additions, field, folder_body, group_bytes, index_layout, layout, open_mapping,
    scoped_ids, serialized, write_with_edits,
)
from native_davis_west import read_mesh_blob
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_node

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "100-construction"))
from native_blum_entry import ANCHOR, HOST, NODE as ENTRY, ORIGIN, OUTWARD, SCALE, TILE, to_scene

KEY = "187-blum-entrance-accessibility-hardware"
NODE = f"{TILE}_w24025049_south_entry_accessibility_hardware"
BASE_HASH = "b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288"
PAGE = "https://odac.berkeley.edu/wayfinding/campus-buildings/blum-hall"


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def columns(mapping, row):
    key = row["key"]
    element = ET.fromstring(group_bytes(mapping, "Geometry", key))
    return geometry_columns(row, read_mesh_blob(element, key))


def triangles(mapping, row):
    return (columns(mapping, row)[0].astype(float) + row["center"]) * SCALE


def triangle_mesh(tri):
    return trimesh.Trimesh(tri.reshape(-1, 3), np.arange(tri.size // 3).reshape(-1, 3), process=False)


def measure(mapping, info):
    wall_rows = [r for r in info["meshes"] if r["node"] == HOST]
    wall = triangle_mesh(np.concatenate([triangles(mapping, row) for row in wall_rows]))
    probes = to_scene([[x, y, .70] for x in (-1.04, -.98, -.92) for y in (-.06, .10, .26)])
    directions = np.tile([-OUTWARD[0], 0, -OUTWARD[1]], (len(probes), 1))
    hits, indices, _ = wall.ray.intersects_location(probes, directions, multiple_hits=False)
    depths = (hits[:, [0, 2]] - ANCHOR[[0, 2]]) @ OUTWARD
    if len(indices) != len(probes) or np.ptp(depths) > .002 or abs(depths.mean() + .056) > .02:
        raise ValueError(f"Expected original wall behind both plaques: {depths}")

    nearby = []
    for row in info["meshes"]:
        if row.get("walkable") and row["node"].startswith(TILE + "_"):
            tri = triangles(mapping, row)
            offsets = tri[:, :, [0, 2]] - ANCHOR[[0, 2]]
            nearby.extend(tri[(offsets.min(axis=1) <= 2).all(axis=1) & (offsets.max(axis=1) >= -2).all(axis=1)])
    feet = to_scene([[x, 0., z] for x in (.38, .53) for z in (.26, .39)])[:, [0, 2]]
    grade = mesh_heights(triangle_mesh(np.asarray(nearby)), feet)
    if not np.isfinite(grade).all() or np.ptp(grade) > .10:
        raise ValueError(f"Unreliable opener footing: {grade}")
    return float(depths.mean()), grade


def hardware(depth, grade):
    parts = []
    silver = [158, 155, 141, 255]
    blue = [28, 86, 155, 255]
    white = [230, 235, 230, 255]

    def add(shape, color):
        shape.visual.vertex_colors = np.tile(color, (len(shape.vertices), 1))
        parts.append(shape)

    def box(center, extents, color):
        add(trimesh.creation.box(extents=extents).apply_translation(center), color)

    def stroke(points, z, radius=.004):
        for a, b in zip(points, points[1:]):
            segment = [[*a, z], [*b, z]]
            add(trimesh.creation.cylinder(radius=radius, segment=segment, sections=7), white)

    floor = float(grade.min() - ANCHOR[1])
    box([.455, floor+.535, .325], [.15, 1.10, .13], silver)
    box([.455, floor+.959, .391], [.087, .108, .008], [37, 39, 35, 255])

    x = -.98
    top, lower = .26, .01
    for y in (top, lower):
        box([x, y, depth+.005], [.118, .118, .018], blue)
    z = depth+.017
    wheel = trimesh.creation.annulus(r_min=.023, r_max=.030, height=.007, sections=20)
    add(wheel.apply_translation([x+.007, top-.014, z]), white)
    head = trimesh.creation.cylinder(radius=.010, height=.007, sections=12)
    add(head.apply_translation([x+.015, top+.039, z]), white)
    stroke([(x+.015, top+.024), (x+.009, top), (x-.023, top),
            (x-.031, top-.026), (x-.046, top-.026)], z)
    for angle in np.linspace(0, 2*np.pi, 7, endpoint=False):
        stroke([(x+r*np.cos(angle+bend), lower+r*np.sin(angle+bend))
                for r, bend in ((.008, .92), (.027, .52), (.046, 0.))], z)

    mesh = trimesh.util.concatenate(parts)
    mesh.vertices = to_scene(mesh.vertices)
    mesh.invert()
    if not all(part.is_volume for part in mesh.split(only_watertight=False)):
        raise ValueError("Hardware contains a non-solid component")
    return mesh, len(parts)


def main():
    base_dir = HERE.parent.parent / "ground-photo-campus-v19-verified"
    base = base_dir / "Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx"
    patch = HERE / "Blum Hall - Native Merge Candidate.rbxlx"
    world = json.loads((base_dir / "Rebuilt/geometry/manifest.json").read_text())
    if (checksum(base) != BASE_HASH or world["meters_per_stud"] != SCALE
            or not np.allclose(world["assembled_origin_east_up_south_m"], ORIGIN)
            or not any(f["id"] == "w24025049" and f["owner"] == TILE for f in world["features"])):
        raise ValueError("Unexpected V19 or world frame")

    spec = {"key": KEY, "baseline": str(base), "patch": str(patch), "nodes": f"^{NODE}$"}
    with open_mapping(base) as original:
        start, end, before = field(original, "manifest")
        after = deepcopy(before)
        entry = [row for row in before["meshes"] if row["node"] == ENTRY]
        if len(entry) != 1 or any(row["node"] == NODE for row in before["meshes"]):
            raise ValueError("Expected one existing south doorway and no hardware node")
        depth, grade = measure(original, before)
        mesh, solids = hardware(depth, grade)
        data = ET.Element("Geometry")
        bounds = pack_node(np.eye(4), mesh, {"vertex_colors": mesh.visual.vertex_colors},
                           np.zeros(3), SCALE, data, ET.Element("Images"), after, NODE, None)
        if len(bounds) != 1 or np.any(bounds[0][0] < after["bounds"][0]) or np.any(bounds[0][1] > after["bounds"][1]):
            raise ValueError("Unexpected native geometry bounds")
        row = after["meshes"][-1]
        row["walkable"] = False
        after["triangles"] += row["faces"]
        geometry = folder_body(original, "Geometry")
        write_with_edits(original, patch, [(start, end, serialized(after)),
                                          (geometry, geometry, ET.tostring(data[0]))])
        with open_mapping(patch) as reopened:
            actual = field(reopened, "manifest")[2]
            if actual != after or scoped_ids(index_layout(layout(original)), reopened, None):
                raise ValueError("Manifest or placement scope changed")
            packed = triangles(reopened, row)
            xyz_error = float(np.max(np.abs(packed - mesh.triangles)))
            colors = columns(reopened, row)[3]
            if (xyz_error > .00002 or not np.array_equal(colors, mesh.visual.vertex_colors[mesh.faces])
                    or group_bytes(reopened, "Geometry", entry[0]["key"]) != group_bytes(original, "Geometry", entry[0]["key"])):
                raise ValueError("Packed hardware or original doorway differs")
            _, new_meshes, images, transferred = additions(deepcopy(before), before, actual, original,
                                                            original, reopened, spec)
            if len(new_meshes) != 1 or images or len(transferred) != 1:
                raise ValueError("Unexpected merge scope")

    spec["patch_sha256"] = checksum(patch)
    root = "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-1_0/buildings-1/"
    receipt = {
        "status": "native_mesh_verified", "feature_id": "w24025049", "baseline_sha256": BASE_HASH,
        "merge_spec": spec, "merge_transfer": transferred,
        "before": {"hardware_nodes": 0, "existing_doorway": ENTRY, "existing_doorway_faces": entry[0]["faces"]},
        "after": {"hardware_nodes": 1, "hardware_faces": row["faces"], "closed_solids": solids,
                  "placement_changes": 0, "doorway_blob_identical": True,
                  "metal_opener_height_m": 1.085, "plaque_width_m": .118,
                  "plaque_local_centers_m": [[-.98, .26, depth+.005], [-.98, .01, depth+.005]],
                  "opener_center_local_station_outward_m": [.455, .325]},
        "observations": {"ground_photos": 2, "components_visible_in_both_photos": 3,
                         "host_wall_rays": 9, "ground_contacts": len(grade),
                         "wall_depth_from_existing_door_anchor_m": depth,
                         "opener_corner_ground_elevations_m": (grade + ORIGIN[1]).tolist(),
                         "packed_max_vertex_error_m": xyz_error},
        "sources": {"photo_page": PAGE, "south_context": root+"Blum-Building.jpg?itok=7VYSZMZY",
                    "entrance_closeup": root+"Blum-Entrance.jpg?itok=mRt8D9y5",
                    "osm": "https://www.openstreetmap.org/way/24025049",
                    "world_frame": str(base_dir / "Rebuilt/geometry/manifest.json")},
        "limits": "Hardware sizes and opener setback are estimated from two photos and the existing doorway. The plaque graphics are simplified geometry. Verification decoded the native payload offline. Studio rendering and operation were not tested.",
    }
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    main()
