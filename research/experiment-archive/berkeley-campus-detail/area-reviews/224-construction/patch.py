"""Fit and verify the photographed center entrance at the Physics North west plaza."""
from pathlib import Path
import base64
from hashlib import file_digest
import json
import re
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import (
    additions, apply_layout, field, folder_body, group_bytes, index_layout, layout, open_mapping,
    scoped_ids, serialized, write_with_edits,
)
from native_doe_north_portico import _verify_mesh
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners
from worldblox.terrain import TerrainFaces


OUT = Path(__file__).resolve().parent
RELEASE = OUT.parents[1] / "ground-photo-campus-v21-verified"
GEOMETRY = RELEASE / "Rebuilt/geometry"
BASELINE = RELEASE / "Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx"
PATCH = OUT / "Physics North west center door.rbxlx"
BASELINE_SHA = "4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b"
HOST = "r02_c05_w874446647_0_0_0_building"
NODE = HOST + "-west-center-door"
KEY = "224-physics-north-west-center-door"
EDGE = "w24024500-e0007"
RETIRED = "facade-w874446647-0-4-8-0"
PHOTO = OUT.parent / "39/physics-access.jpg"
PLAN = OUT.parent / "47/space-plan.pdf"


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def packed(source, row):
    group = ET.fromstring(group_bytes(source, "Geometry", row["key"]))
    return base64.b64decode("".join(child.find("./Properties/string[@name='Value']").text
                                   for child in group.findall("Item")), validate=True)


def quad(output, left, bottom, right, top, depth, tint):
    points = [[left, bottom, depth], [right, bottom, depth],
              [right, top, depth], [left, top, depth]]
    for indices in ([0, 1, 2], [0, 2, 3]):
        output.append(([points[index] for index in indices], tint))


def door_surface(width, height):
    # Unit frame traced in a near-frontal photograph. Colors are sampled-style solid fills.
    parts = []
    frame = [115, 119, 115, 255]
    dark = [35, 44, 47, 255]
    glass = [54, 68, 78, 255]
    block = [86, 93, 92, 255]

    def q(left, bottom, right, top, depth, color):
        quad(parts, left, bottom, right, top, depth, color)

    q(0, 0, 1, 1, .023, dark)
    q(.055, .025, .945, .405, .026, glass)
    q(.055, .413, .945, .655, .026, glass)
    q(.055, .662, .945, .97, .026, block)
    for x in (0, .475, .955):
        q(x, 0, x + .045, .405 if x == .475 else 1, .031, frame)
    for y in (0, .395, .65, .978):
        q(0, y, 1, y + .022, .032, frame)
    q(.15, .035, .422, .365, .028, dark)
    q(.576, .035, .85, .365, .028, dark)
    # The photo resolves four columns and four rows of dark circular transom insets.
    for y in np.linspace(.697, .933, 4):
        for x in np.linspace(.22, .78, 4):
            angles = np.linspace(0, 2 * np.pi, 11)
            ring = np.column_stack((x + .049 * np.cos(angles),
                                    y + .020 * np.sin(angles), np.full(11, .030)))
            for a, b in zip(ring[:-1], ring[1:], strict=True):
                parts.append(([[x, y, .030], a, b], dark))
    faces = np.array([face for face, _ in parts], dtype=float)
    faces *= [width, height, 1]
    colors = np.repeat(np.array([color for _, color in parts], dtype=np.uint8)[:, None], 3, axis=1)
    return faces, colors


def front_hits(triangles, station, elevation):
    """Intersect a facade-normal ray in local station, elevation, depth coordinates."""
    sample = np.array([station, elevation])
    valid = ((triangles[..., :2].min(axis=1) <= sample) &
             (triangles[..., :2].max(axis=1) >= sample)).all(axis=1)
    hits = []
    for triangle in triangles[valid]:
        a, b, c = triangle[:, :2]
        matrix = np.column_stack((b - a, c - a))
        if abs(np.linalg.det(matrix)) < 1e-9:
            continue
        u, v = np.linalg.solve(matrix, sample - a)
        if min(u, v, 1 - u - v) >= -1e-8:
            hits.append(float(np.array([1 - u - v, u, v]) @ triangle[:, 2]))
    return hits


def main():
    assert sha(BASELINE) == BASELINE_SHA
    manifest = json.loads((GEOMETRY / "manifest.json").read_text())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    edge = json.loads(Path("build/wall-observability/edges.json").read_text())["features"][EDGE]
    start, along, outward = (np.array(edge[key]) for key in ("start", "axis", "outward"))
    scale_px = 198 / 15.24
    plan_run = (998 - 254) / scale_px
    assert abs(plan_run - edge["length_m"]) < .20
    # Plan x increases southward, while mapped station increases northward.
    opening = np.array([(998 - 643) / scale_px, (998 - 611) / scale_px])
    width = float(np.diff(opening)[0])
    # Photo jambs are ~100 px apart and approximately 242 px from head to sill.
    height = width * 242 / 100
    center_xy = start + opening.mean() * along
    t = next(row for row in manifest["tiles"] if row["id"] == "r02_c05")
    terrain = TerrainFaces(np.array(t["bounds_east_south_m"]),
                           np.load(GEOMETRY / "terrain/r02_c05.npy"))
    grade = terrain.height(center_xy + np.array([[.12], [.65], [1.15]]) * outward)
    assert np.ptp(grade) < .12
    threshold = float(np.median(grade))
    with open_mapping(BASELINE) as before:
        first, last, old = field(before, "manifest")
        scale = old["metersPerStud"]
        assert scale == .28
        rows = {row["node"]: row for row in old["meshes"]}
        host = rows[HOST + "-wall-finish"]
        wall = (geometry_columns(host, packed(before, host))[0] + host["center"]) * scale + origin
        local = wall[..., [0, 2]] - start
        stations = local @ along
        depths = local @ outward
        aligned = (np.abs(depths) < .065).all(axis=1)
        near = aligned & (stations.min(axis=1) < opening[1]) & (stations.max(axis=1) > opening[0])
        assert near.any(), "Mapped entry must intersect the packed west wall"
        assert wall[near, :, 1].min() <= threshold
        assert wall[near, :, 1].max() >= threshold + height

        old_layout = index_layout(layout(before))
        overlapping = {}
        for placement, (_, record) in old_layout.items():
            if record.get("feature") != "w874446647":
                continue
            anchor = np.array(record["xyz"]) + origin
            station = (anchor[[0, 2]] - start) @ along
            depth = (anchor[[0, 2]] - start) @ outward
            if abs(depth) > .7 or not opening[0] - 3 < station < opening[1] + 3:
                continue
            kit = rows["Kit-" + record["kit"]]
            kit_vertices = (geometry_columns(kit, packed(before, kit))[0] + kit["center"]) * scale
            direction = np.array(record["along"])
            normal = np.array([direction[1], -direction[0]])
            positions = (anchor[[0, 2]] + kit_vertices[..., :1] * record["widthScale"] * direction
                         + kit_vertices[..., 2:] * record.get("depthScale", 1) * normal)
            spans = (positions - start) @ along
            ys = anchor[1] + kit_vertices[..., 1] * record.get("heightScale", 1)
            if spans.min() < opening[1] and spans.max() > opening[0] and ys.min() < threshold + height and ys.max() > threshold:
                overlapping[placement] = {
                    "kit": record["kit"], "station_m": [float(spans.min()), float(spans.max())],
                    "height_m": [float(ys.min()), float(ys.max())],
                }
        assert set(overlapping) == {RETIRED}
        assert overlapping[RETIRED]["kit"] == "Inset-HouseEntry"
        retired = {RETIRED: (old_layout[RETIRED], None)}

        local_faces, colors = door_surface(width, height)
        xy = start + (opening[0] + local_faces[..., :1]) * along + local_faces[..., 2:] * outward
        world = np.stack((xy[..., 0], threshold + local_faces[..., 1], xy[..., 1]), axis=-1)[:, ::-1]
        colors = colors[:, ::-1]
        studs = (world - origin) / scale
        center = (studs.min(axis=(0, 1)) + studs.max(axis=(0, 1))) / 2
        normals = np.cross(studs[:, 1] - studs[:, 0], studs[:, 2] - studs[:, 0])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        blob, counts = pack_corners([
            (studs - center, "<f4"), (np.repeat(normals[:, None], 3, axis=1), "<f4"),
            (np.zeros((*studs.shape[:2], 2)), "<f4"), (colors, "u1"),
        ])
        row = dict(node=NODE, key=KEY, center=center.tolist(), counts=counts, maps={}, tile=None,
                   chunk=1, faces=len(studs), doubleSided=True, walkable=False)
        _verify_mesh(row, blob, old)
        meta = {**old, "meshes": [*old["meshes"], row], "triangles": old["triangles"] + len(studs)}
        folder = ET.Element("Geometry")
        put_bytes(folder, KEY, blob)
        pos = folder_body(before, "Geometry")
        edits = [(first, last, serialized(meta)), (pos, pos, ET.tostring(folder[0])),
                 *apply_layout(before, retired)]
        write_with_edits(before, PATCH, edits)
        spec = dict(key=KEY, baseline=str(BASELINE), patch=str(PATCH), patch_sha256=sha(PATCH),
                    nodes="^" + re.escape(NODE) + "$", placements="^" + re.escape(RETIRED) + "$")
        with open_mapping(PATCH) as after:
            actual = field(after, "manifest")[2]
            assert actual == meta and packed(after, row) == blob
            replay = (geometry_columns(row, packed(after, row))[0] + center) * scale + origin
            error = float(np.abs(replay - world).max())
            assert error < .00001
            relative = replay[..., [0, 2]] - start
            packed_local = np.stack((relative @ along, replay[..., 1], relative @ outward), axis=-1)
            wall_local = np.stack((stations, wall[..., 1], depths), axis=-1)
            clearance = []
            for u in (.08, .27, .49, .71, .92):
                for v in (.08, .27, .52, .76, .92):
                    station, level = opening[0] + u * width, threshold + v * height
                    door_hits = front_hits(packed_local, station, level)
                    wall_hits = front_hits(wall_local, station, level)
                    assert door_hits and (not wall_hits or max(door_hits) > max(wall_hits))
                    if wall_hits:
                        clearance.append(max(door_hits) - max(wall_hits))
            assert clearance

            assert scoped_ids(old_layout, after, spec["placements"]) == retired
            _, _, _, transfer = additions(old, old, actual, before, before, after, spec)
            assert [record["node"] for record in transfer] == [NODE]
            read_cursor = write_cursor = 0
            for lo, hi, replacement in sorted(edits):
                length = lo - read_cursor
                assert before[read_cursor:lo] == after[write_cursor:write_cursor + length]
                read_cursor, write_cursor = hi, write_cursor + length + len(replacement)
            assert before[read_cursor:] == after[write_cursor:]

    receipt = dict(
        status="native_mesh_verified", merge_eligible=True, merge_spec=spec, baseline_sha256=BASELINE_SHA,
        source_objects=["w874446647", "w24024500.0"], sources="SOURCES.md",
        evidence_sha256={"plan": sha(PLAN), "photograph": sha(PHOTO)},
        observed_geometry=dict(edge=EDGE, scaled_plan_wall_m=plan_run, mapped_wall_m=edge["length_m"],
            opening_stations_m=opening.tolist(), width_m=width, photo_estimated_height_m=height,
            threshold_m=threshold, threshold_native_grade_samples_m=grade.tolist(),
            outward_render_offsets_m=[.023, .032], triangles=len(studs), packed_max_error_m=error,
            facade_rays_with_visible_door=25, facade_rays_with_wall_behind=len(clearance),
            minimum_door_over_wall_clearance_m=min(clearance),
            changed_nodes=[NODE], changed_placements=overlapping, unrelated_bytes="identical"),
    )
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
