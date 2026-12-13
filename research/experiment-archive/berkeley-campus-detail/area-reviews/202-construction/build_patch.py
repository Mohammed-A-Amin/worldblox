"""Add photo-matched details to the already registered V20 Haas courtyard entrance."""
import json
from pathlib import Path
import re
import runpy
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import (
    additions, field, folder_body, group_bytes, index_layout, layout,
    open_mapping, scoped_ids, serialized, write_with_edits,
)
from surveyed_crossings import checksum
from worldblox.studio_preview import pack_node, preview_document

OUT = Path(__file__).resolve().parent
CAMPUS = OUT.parents[1]
V20 = CAMPUS / "ground-photo-campus-v20-verified"
BASE = V20 / "Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx"
PATCH = OUT / "Haas Bakar Faculty Building - Courtyard Entry Details.rbxlx"
BASE_HASH = "45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94"
PRIOR = OUT.parent / "107-construction"
SOURCE = runpy.run_path(str(PRIOR / "replay.py"))
HOST = SOURCE["NODE"]
NODE = HOST + "-photo-details"
COLOR = (42, 38, 32, 255)

def decode(mapping, row, scale):
    xml = group_bytes(mapping, "Geometry", row["key"])
    blob = virtual_blobs(ET.fromstring(b"<root>" + xml + b"</root>"))[row["key"]]
    return (geometry_columns(row, blob)[0] + row["center"]) * scale

def make_details():
    solids = []
    controls = []

    def mounted_box(name, x, y, width, height, surface, projection, color):
        mesh = trimesh.creation.box(extents=[width, height, projection + .002])
        mesh.apply_translation([x, y, surface + (projection - .002) / 2])
        mesh.visual.vertex_colors = color
        solids.append(mesh)
        controls.append(dict(name=name, center_station_height_m=[x, y],
                             width_m=width, height_m=height, mount_depth_m=surface,
                             outward_projection_m=projection))

    for name, station in (("left", 2.465), ("right", 5.925)):
        mounted_box(name + " sconce diffuser", station, 2.67, .055, .94, .35, .014,
                    (213, 212, 202, 255))
    mounted_box("right pier access reader", 5.93, .93, .14, .21, .27, .032, (35, 36, 33, 255))
    mounted_box("reader face strip", 5.93, .95, .026, .11, .302, .002, (177, 176, 157, 255))
    mounted_box("lower right pier wall plate", 5.93, .24, .095, .09, .27, .012, (147, 139, 120, 255))

    vertices, faces = [], []
    for words, y, width, height, surface in (
        ("BARBARA AND GERSON BAKAR", 5.945, 2.35, .112, .205),
        ("FACULTY BUILDING", 5.771, 1.61, .125, .24),
    ):
        # Trace a newly typeset mask as outward-facing triangles, with no source photo pixels.
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 26)
        left, top, right, bottom = font.getbbox(words)
        mask = Image.new("1", (right - left, bottom - top))
        ImageDraw.Draw(mask).text((-left, -top), words, font=font, fill=1)
        mask = mask.crop(mask.getbbox())
        controls.append(dict(name=words, center_station_height_m=[4.23, y], width_m=width,
                             height_m=height, mount_depth_m=surface, outward_projection_m=.002))
        for row, scanline in enumerate(np.asarray(mask)):
            edges = np.flatnonzero(np.diff(np.r_[False, scanline, False]))
            upper, lower = [y + (.5 - p / mask.height) * height for p in (row, row + 1)]
            for start, end in edges.reshape(-1, 2):
                x0, x1 = [4.23 + (p / mask.width - .5) * width for p in (start, end)]
                z = surface + .002
                i = len(vertices)
                vertices.extend([(x0, lower, z), (x1, lower, z), (x1, upper, z), (x0, upper, z)])
                faces.extend([(i, i + 1, i + 2), (i, i + 2, i + 3)])
    lettering = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    lettering.visual.vertex_colors = COLOR
    assert all(piece.is_watertight for piece in solids)
    return trimesh.util.concatenate([*solids, lettering]), controls

def main():
    assert checksum(BASE) == BASE_HASH
    campus_manifest = json.loads((V20 / "Rebuilt/geometry/manifest.json").read_text())
    along, outward = SOURCE["frame"]()
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack(([along[0], 0, along[1]], [0, 1, 0],
                                         [outward[0], 0, outward[1]]))
    x, z = SOURCE["ENDS"][0]
    transform[:3, 3] = [x, SOURCE["GROUND"], z]
    mesh, controls = make_details()
    with open_mapping(BASE) as frozen:
        start, stop, before = field(frozen, "manifest")
        scale = before["metersPerStud"]
        assert scale == campus_manifest["meters_per_stud"] == SOURCE["SCALE"]
        host_row, = [row for row in before["meshes"] if row["node"] == HOST]
        host_triangles = decode(frozen, host_row, scale)
        expected_host = SOURCE["entrance_mesh"]().triangles
        assert np.max(np.abs(host_triangles - expected_host)) < 3e-5
        local = (host_triangles - transform[:3, 3]) @ transform[:3, :3]
        host = trimesh.Trimesh(vertices=local.reshape(-1, 3),
                               faces=np.arange(local.size // 3).reshape(-1, 3), process=False)
        for control in controls:
            cx, cy = control["center_station_height_m"]
            half_width, half_height = .49 * np.array([control["width_m"], control["height_m"]])
            probes = [[cx + dx, cy + dy, .5] for dx in (-half_width, 0, half_width)
                      for dy in (-half_height, 0, half_height)]
            if control["name"] == "reader face strip":
                # The strip mounts on the new reader, which is checked against V20 separately.
                continue
            hits, ids, _ = host.ray.intersects_location(probes, [[0, 0, -1]] * len(probes))
            depths = [max(hits[ids == index, 2]) for index in range(len(probes))]
            error = float(max(abs(depth - control["mount_depth_m"]) for depth in depths))
            assert error < .00003, (control, depths)
            control["max_mount_readback_error_m"] = error

        _, _, geometry, images, packed = preview_document("Haas courtyard entry details", scale)
        extents, = pack_node(transform, mesh, {"vertex_colors": mesh.visual.vertex_colors},
                             np.zeros(3), scale, geometry, images, packed, NODE, "r02_c08")
        row, = packed["meshes"]
        row["walkable"] = False
        row["key"] = "haas-bakar-entry-details-v20"
        geometry[-1].find("Properties/string[@name='Name']").text = row["key"]
        assert all(old["node"] != NODE and old["key"] != row["key"] for old in before["meshes"])
        lo, hi = np.asarray(before["bounds"])
        assert np.all(extents[0] >= lo) and np.all(extents[1] <= hi)
        after = {**before, "meshes": [*before["meshes"], row],
                 "triangles": before["triangles"] + row["faces"]}
        where = folder_body(frozen, "Geometry")
        edits = [(start, stop, serialized(after)), (where, where, ET.tostring(geometry[-1]))]
        write_with_edits(frozen, PATCH, edits)

        spec = dict(key="202-haas-bakar-courtyard-details", baseline=str(BASE), patch=str(PATCH),
                    patch_sha256=checksum(PATCH), nodes="^" + re.escape(NODE) + "$")
        with open_mapping(PATCH) as candidate:
            reopened = field(candidate, "manifest")[2]
            assert reopened == after
            assert not scoped_ids(index_layout(layout(frozen)), candidate, None)
            main = {**before, "meshes": list(before["meshes"])}
            _, added, added_images, report = additions(
                main, before, reopened, frozen, frozen, candidate, spec)
            assert len(added) == 1 and not added_images
            assert [item["node"] for item in report] == [NODE]
            expected = trimesh.transform_points(mesh.triangles.reshape(-1, 3), transform)
            actual = decode(candidate, row, scale).reshape(-1, 3)
            readback_error = float(np.max(np.abs(actual - expected)))
            assert readback_error < .00003
            cursor = offset = 0
            for begin, end, replacement in sorted(edits):
                count = begin - cursor
                for first in range(0, count, 4 << 20):
                    last = min(count, first + (4 << 20))
                    assert candidate[offset + first:offset + last] == frozen[cursor + first:cursor + last]
                offset += count + len(replacement)
                cursor = end
            assert candidate[offset:] == frozen[cursor:]
    assert checksum(BASE) == BASE_HASH
    receipt = {
        "status": "native_mesh_verified", "feature_id": SOURCE["FEATURE"],
        "baseline_sha256": BASE_HASH, "bounds_wsen": campus_manifest["bounds_wsen"],
        "assembled_origin_east_up_south_m": campus_manifest["assembled_origin_east_up_south_m"],
        "merge_spec": spec, "native_mesh": row, "merge_dry_run": report,
        "wall_endpoints_assembled_east_south_m": SOURCE["ENDS"].tolist(),
        "threshold_assembled_y_m": SOURCE["GROUND"] + .055,
        "details": controls, "assembled_mesh_bounds_m": [actual.min(0).tolist(), actual.max(0).tolist()],
        "maximum_packed_vertex_error_m": readback_error,
        "sources": {"photo_url": SOURCE["PHOTO"], "cached_photo": str(PRIOR / "entrance.jpg"),
                    "cached_photo_sha256": checksum(PRIOR / "entrance.jpg"),
                    "building_map_url": SOURCE["MAP"], "wall_and_grade_control": str(PRIOR / "receipt.json")},
        "observed_checks": ["Frozen SHA matched before and after", "Packed host matched prior entrance triangles",
                            "Photo additions fit outward surfaces at sampled corners and centers",
                            "Native vertex readback and merge helper dry-run passed",
                            "All bytes outside the manifest and inserted Geometry group matched V20",
                            "No procedural placements changed"],
        "limitations": ["Photo-relative letter and hardware sizes, font, colors and projections are approximate.",
                        "No Studio render or walk test. The addition is noncolliding exterior detail."],
    }
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"{row['faces']} faces, maximum native vertex error {readback_error:.3g} m")

if __name__ == "__main__":
    main()
