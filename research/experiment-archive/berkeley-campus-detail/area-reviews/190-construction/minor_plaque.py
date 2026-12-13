"""Place the photographed School of Optometry plaque beside Minor Hall's east door."""
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh
from shapely.geometry import Polygon, Point

from benchmark_native import geometry_columns, load_place, once, read, virtual_blobs
from merge_checked_native import (
    additions, field, folder_body, group_bytes, index_layout, layout,
    open_mapping, scoped_ids, serialized, write_with_edits,
)
from surveyed_crossings import checksum
from worldblox.studio_preview import pack_node

OUT = Path(__file__).resolve().parent
BUILD = OUT.parents[1]
V19 = BUILD / "ground-photo-campus-v19-verified"
BASE = once(V19)
DIGEST = "b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288"
HOST = "r03_c07_w24024672_0_0_0_building"
NODE = HOST + "-east-optometry-plaque"
CENTER = np.array([306.9457697052902, 49.30363006591797, 51.077849691451036])
EAST, SOUTH = 0.0806044516970121, 0.9967461674702461
FRAME = np.array([[EAST, 0, -SOUTH], [0, 1, 0], [SOUTH, 0, EAST]])


def packed_triangles(mapping, row, scale):
    blob = virtual_blobs(ET.fromstring(b"<root>" + group_bytes(mapping, "Geometry", row["key"]) + b"</root>"))
    return (geometry_columns(row, blob[row["key"]])[0] + row["center"]) * scale


def wall_depths(wall, x, y):
    depths = []
    for tri in wall:
        poly = Polygon(tri[:, :2])
        if poly.area < 1e-7 or not poly.covers(Point(x, y)):
            continue
        barycentric = np.linalg.solve(np.vstack((tri[:, :2].T, np.ones(3))), [x, y, 1])
        depths.append(float(barycentric @ tri[:, 2]))
    return sorted(depths)


def inspect_source(mapping):
    manifest = field(mapping, "manifest")[2]
    scene = read(V19 / "Rebuilt/geometry/manifest.json")
    building, = (row for row in scene["features"] if row["id"] == "w24024672")
    assert building["owner"] == "r03_c07" and manifest["metersPerStud"] == .28
    rows = {row["node"]: row for row in manifest["meshes"] if HOST in row["node"]}
    wall, entry = [
        (packed_triangles(mapping, rows[HOST + suffix], .28) - CENTER) @ FRAME
        for suffix in ("-wall-finish", "-photo-entrance")
    ]
    return manifest, scene, rows, wall, entry


if __name__ == "__main__" and "--probe" in sys.argv:
    assert checksum(BASE) == DIGEST
    with open_mapping(BASE) as mapping:
        _, scene, rows, wall, entry = inspect_source(mapping)
        print(scene["assembled_origin_east_up_south_m"])
        print({name: row["faces"] for name, row in rows.items()})
        print(entry.min((0, 1)), entry.max((0, 1)))
        for y in [-.25, -.05, .15]:
            print(y, [(x, wall_depths(wall, x, y)) for x in (1.42, 1.50, 1.65, 1.85, 2.05, 2.25)])


def make_plaque(wall, entry):
    x, y = 1.86, -.13
    width, height = .52, .29
    assert x - width / 2 > entry[:, :, 0].max()
    controls = [
        wall_depths(wall, u, v)[0]
        for u in np.linspace(x - width / 2, x + width / 2, 3)
        for v in np.linspace(y - height / 2, y + height / 2, 3)
    ]
    depth = min(controls)
    assert 0 < max(controls) - depth < .001
    front = depth - .019
    pieces = []

    def block(u, v, w, h, outer, inner, color):
        mesh = trimesh.creation.box(extents=[w, h, inner - outer])
        mesh.apply_translation([u, v, (outer + inner) / 2])
        mesh.visual.vertex_colors = np.tile((*color, 255), (len(mesh.vertices), 1))
        pieces.append(mesh)

    block(x, y, width, height, front, depth + .006, (68, 67, 61))
    block(x, y, width - .027, height - .027, front - .003, front + .001, (109, 106, 93))

    # Convert a serif mask into front-facing letter faces. No source photo pixels are embedded.
    mask = Image.new("1", (144, 80))
    draw = ImageDraw.Draw(mask)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf", 18)
    for line, baseline in (("SCHOOL OF", 23), ("OPTOMETRY", 52)):
        draw.text((72, baseline), line, font=font, fill=1, anchor="mm")
    vertices, faces = [], []
    for j, scanline in enumerate(np.asarray(mask)):
        edges = np.flatnonzero(np.diff(np.r_[False, scanline, False]))
        for start, stop in edges.reshape(-1, 2):
            left, right = [x + (px / 144 - .5) * width for px in (stop, start)]
            top, bottom = [y + (.5 - py / 80) * height for py in (j, j + 1)]
            z = front - .004
            i = len(vertices)
            vertices.extend([(left, bottom, z), (left, top, z), (right, top, z), (right, bottom, z)])
            faces.extend([(i, i + 2, i + 1), (i, i + 3, i + 2)])
    letters = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    assert np.all(letters.face_normals[:, 2] < 0)
    letters.visual.vertex_colors = np.tile((41, 40, 35, 255), (len(vertices), 1))
    pieces.append(letters)
    mesh = trimesh.util.concatenate(pieces)
    mesh.vertices = mesh.vertices @ FRAME.T + CENTER
    return mesh, controls, [x, y, width, height, front, depth + .006]


def main():
    assert checksum(BASE) == DIGEST
    patch = OUT / "Minor Hall - East Entrance Plaque.rbxlx"
    with open_mapping(BASE) as base:
        meta, scene, rows, wall, entry = inspect_source(base)
        original = field(base, "manifest")
        assert not any(row["node"] == NODE for row in meta["meshes"])
        mesh, controls, dimensions = make_plaque(wall, entry)
        arrays, images = ET.Element("Geometry"), ET.Element("Images")
        bounds, = pack_node(np.eye(4), mesh, {"vertex_colors": mesh.visual.vertex_colors},
                            np.zeros(3), .28, arrays, images, meta, NODE, None)
        assert np.all(bounds[0] >= meta["bounds"][0]) and np.all(bounds[1] <= meta["bounds"][1])
        row = meta["meshes"][-1]
        row["walkable"] = False
        meta["triangles"] += row["faces"]
        assert len(arrays) == 1 and not len(images)
        geometry = folder_body(base, "Geometry")
        edits = [
            (original[0], original[1], serialized(meta)),
            (geometry, geometry, ET.tostring(arrays[0], encoding="utf-8")),
        ]
        write_with_edits(base, patch, edits)
        checked, placements, blobs, _, _ = load_place(patch)
        assert checked == meta
        scope = "^" + re.escape(NODE) + "$"
        spec = {"key": "190-minor-hall", "baseline": str(BASE), "patch": str(patch),
                "patch_sha256": checksum(patch), "nodes": scope}
        with open_mapping(patch) as candidate:
            old = original[2]
            assert old["meshes"] == meta["meshes"][:-1] and old["images"] == meta["images"]
            assert old["bounds"] == checked["bounds"] and old["metersPerStud"] == checked["metersPerStud"]
            assert not scoped_ids(index_layout(layout(base)), candidate, None)
            _, new_arrays, added_images, audit = additions(
                field(base, "manifest")[2], old, checked, base, base, candidate, spec
            )
            assert len(new_arrays) == 1 and not added_images and len(audit) == 1
            source_pos = candidate_pos = 0
            for lo, hi, replacement in [*sorted(edits), (len(base), len(base), b"")]:
                for start in range(source_pos, lo, 4 << 20):
                    end = min(lo, start + (4 << 20))
                    offset = candidate_pos - source_pos
                    assert base[start:end] == candidate[start + offset:end + offset]
                candidate_pos += lo - source_pos
                assert candidate[candidate_pos:candidate_pos + len(replacement)] == replacement
                candidate_pos += len(replacement)
                source_pos = hi
            assert candidate_pos == len(candidate)
        positions = (geometry_columns(row, blobs[row["key"]])[0] + row["center"]) * .28
        error = float(np.max(abs(positions - mesh.triangles)))
        assert error < .00003 and not row["walkable"]
    assert checksum(BASE) == DIGEST
    x, y, width, height, front, back = dimensions
    center_world = (np.array([x, y, (front + back) / 2]) @ FRAME.T + CENTER
                    + scene["assembled_origin_east_up_south_m"])
    receipt = {
        "status": "native_mesh_verified", "feature_id": "w24024672",
        "baseline_sha256": DIGEST, "merge_spec": spec, "changed_nodes": [row],
        "before": {"east_entrance_triangles": rows[HOST + "-photo-entrance"]["faces"], "plaque_meshes": 0},
        "after": {"east_entrance_triangles": rows[HOST + "-photo-entrance"]["faces"], "plaque_meshes": 1,
                  "plaque_triangles": row["faces"], "text": ["SCHOOL OF", "OPTOMETRY"],
                  "width_m": width, "height_m": height, "mount_center_east_up_south_m": center_world.tolist(),
                  "center_along_wall_from_door_m": x, "center_above_native_sill_m": y + 1.07,
                  "back_intersection_with_wall_m": [back - max(controls), back - min(controls)]},
        "observations": {"ground_photos_showing_plaque": 2, "native_wall_attachment_probes": len(controls),
                         "independent_plaque_dimension_measurements": 0,
                         "native_wall_depths_m": controls},
        "evidence": [
            "https://dac.berkeley.edu/wayfinding/campus-buildings/minor-hall",
            "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-2/buildings-2/Minor-Building.jpg?itok=Jq6oYPOd",
            "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-2/buildings-2/Minor-Entrance.jpg?itok=o3QJ62zM",
            "https://www.openstreetmap.org/way/24024672",
            str(V19 / "Rebuilt/geometry/manifest.json"),
        ],
        "limitations": "Photo-relative position, size, finish, and typeface are estimates. The two photos show a two-line plaque south of the door jamb. The plaque mounting was probed against the packed wall, with no independent survey of the lettering or plaque size. Native payload verified offline.",
        "verification": {"packed_place_reopened": True, "original_geometry_groups_identical": len(old["meshes"]),
                         "facade_placements_identical": len(placements["modules"]), "images_added": 0,
                         "max_packed_vertex_error_m": error, "merge_scope_accepted": audit, "studio_run": False},
    }
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__" and "--probe" not in sys.argv:
    main()
