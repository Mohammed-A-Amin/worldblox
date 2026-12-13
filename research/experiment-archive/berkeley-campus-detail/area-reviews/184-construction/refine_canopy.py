"""Repack the lowest Etcheverry canopy with split concrete support ribs."""

import base64
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import (
    checksum, field, group_bytes, open_mapping, packed_group, serialized, write_with_edits,
)
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

HERE = Path(__file__).resolve().parent
DETAIL = HERE.parents[1]
V19 = DETAIL / "ground-photo-campus-v19-verified"
BASE = V19 / "Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx"
BASE_SHA = "b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288"
PATCH = HERE / "Berkeley Campus - V19 Etcheverry Canopy.rbxlx"
NODE = "Etcheverry-South-Entrance-Canopy"
ALONG = np.array([-0.9870335922688944, 0.16051382411730725])
OUT = np.array([0.16051382411730725, 0.9870335922688944])
START = np.array([693.2002199640114, 5.583000772001088])
EDGE_ID = "w24024292-e0004"
RIB_WIDTH = 0.14


def unpack(mapping, row):
    group = group_bytes(mapping, "Geometry", row["key"])
    value = base64.b64decode(b"".join(re.findall(rb'<string name="Value">([^<]*)', group)), validate=True)
    return geometry_columns(row, value)


def local(xyz, row, origin):
    world = (xyz + row["center"]) * 0.28 + origin
    delta = world[..., [0, 2]] - START
    return np.stack((delta @ ALONG, world[..., 1] - origin[1], delta @ OUT), axis=-1)


def bounds(xyz, row, origin):
    points = local(xyz, row, origin).reshape(-1, 3)
    return np.array([points.min(axis=0), points.max(axis=0)])


def split_support(xyz, row, origin):
    limits = bounds(xyz, row, origin)
    width = limits[1, 0] - limits[0, 0]
    offset = local(xyz, row, origin)[..., 0] - limits[0, 0]
    ribs = []
    for start in (0, width - RIB_WIDTH):
        rib = xyz.copy()
        delta = (start + offset * (RIB_WIDTH / width) - offset) / 0.28
        rib[..., [0, 2]] = xyz[..., [0, 2]] + delta[..., None] * ALONG
        ribs.append(rib)
    return np.concatenate(ribs)


def build(origin):
    with open_mapping(BASE) as source:
        a, b, meta = field(source, "manifest")
        row, = (row for row in meta["meshes"] if row["node"] == NODE)
        assert meta["metersPerStud"] == 0.28 and row["faces"] == 180 and not row["walkable"]
        xyz, *attributes = unpack(source, row)
        for i, mid in ((12, 2.1), (24, 12.1)):
            np.testing.assert_allclose(
                bounds(xyz[i:i+12], row, origin),
                [[mid-.19, 48.56, -.06], [mid+.19, 48.98, 1.61]],
                atol=0.00001,
            )
        position = [xyz[:12], split_support(xyz[12:24], row, origin),
                    split_support(xyz[24:36], row, origin), xyz[36:]]
        columns = [np.concatenate(position)]
        for column in attributes:
            columns.append(np.concatenate([column[:12], column[12:24], column[12:24],
                                           column[24:36], column[24:36], column[36:]]))
        blob, counts = pack_corners(zip(columns, ("<f4", "<f4", "<f4", "u1"), strict=True))
        wrapper = ET.Element("geometry")
        put_bytes(wrapper, row["key"], blob)
        row.update(counts=counts, faces=len(columns[0]))
        meta["triangles"] += row["faces"] - 180
        group_start, group_end = packed_group(source, "Geometry", row["key"])
        write_with_edits(source, PATCH, [(a, b, serialized(meta)),
            (group_start, group_end, ET.tostring(wrapper[0], encoding="utf-8"))])
    (HERE / "conversion.json").write_text(json.dumps({"place": PATCH.name, **meta}, indent=2) + "\n")


def verify(origin):
    with open_mapping(BASE) as source, open_mapping(PATCH) as patched:
        a, b, old = field(source, "manifest")
        c, d, new = field(patched, "manifest")
        left, = (row for row in old["meshes"] if row["node"] == NODE)
        right, = (row for row in new["meshes"] if row["node"] == NODE)
        assert {**left, "faces": 204, "counts": right["counts"]} == right
        assert {**old, "meshes": [right if row == left else row for row in old["meshes"]],
                "triangles": old["triangles"] + 24} == new
        p, q = packed_group(source, "Geometry", left["key"])
        r, s = packed_group(patched, "Geometry", right["key"])
        # Equal bytes outside the two exact edit spans cover layouts, runtimes,
        # materials, and all other packed mesh groups.
        for old_range, new_range in zip(sorted([(a, b), (p, q)]), sorted([(c, d), (r, s)])):
            assert old_range[0] < old_range[1] and new_range[0] < new_range[1]
        old_spans = sorted([(a, b), (p, q)])
        new_spans = sorted([(c, d), (r, s)])
        for (i, j), (k, l) in zip(
            [(0, old_spans[0][0]), (old_spans[0][1], old_spans[1][0]), (old_spans[1][1], len(source))],
            [(0, new_spans[0][0]), (new_spans[0][1], new_spans[1][0]), (new_spans[1][1], len(patched))],
        ):
            assert j-i == l-k
            for step in range(0, j-i, 4 << 20):
                count = min((4 << 20), j-i-step)
                assert source[i+step:i+step+count] == patched[k+step:k+step+count]
        original = unpack(source, left)
        altered = unpack(patched, right)
        for before, after in zip(original, altered):
            np.testing.assert_array_equal(before[:12], after[:12])
            np.testing.assert_array_equal(before[36:], after[60:])
        xyz, normals, _, colors = altered
        cross = np.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0])
        assert np.isfinite(xyz).all() and np.all(np.einsum("ij,ij->i", cross, normals[:,0]) > 0)
        np.testing.assert_array_equal(colors[12:60], np.broadcast_to([148, 139, 121, 255], (48, 3, 4)))
        before = [bounds(original[0][i:i+12], left, origin) for i in (12, 24)]
        after = [bounds(xyz[i:i+12], right, origin) for i in (12, 24, 36, 48)]
        for (left_rib, right_rib), previous in zip((after[:2], after[2:]), before):
            np.testing.assert_allclose([left_rib[0], right_rib[1]], previous, atol=0.00001)
            np.testing.assert_allclose(
                [left_rib[1,0]-left_rib[0,0], right_rib[0,0]-left_rib[1,0],
                 right_rib[1,0]-right_rib[0,0]], [.14,.10,.14], atol=0.00001)
    assert json.loads((HERE / "conversion.json").read_text()) == {"place": PATCH.name, **new}
    return {
        "unchanged_mesh_groups": len(old["meshes"]) - 1,
        "preserved_canopy_faces": 156,
        "canopy_faces_before": 180,
        "canopy_faces_after": 204,
        "support_bounds_before_m": np.round(before, 5).tolist(),
        "support_bounds_after_m": np.round(after, 5).tolist(),
        "byte_identical_outside_manifest_and_target_group": True,
        "finite_vertices_and_outward_winding": True,
        "conversion_sidecar_matches": True,
        "studio_runtime": "unrun",
    }


def main():
    assert checksum(BASE) == BASE_SHA
    origin = np.asarray(json.loads((V19 / "Rebuilt/geometry/manifest.json").read_text())[
        "assembled_origin_east_up_south_m"])
    assert np.array_equal(origin, [783.0683062573597, 57.0, 405.1282866519269])
    build(origin)
    receipt = {
        "status": "verified",
        "feature": "w24024292",
        "survey_edge": EDGE_ID,
        "baseline_sha256": BASE_SHA,
        "observation_counts": {"ground_photos_reviewed": 3, "clear_lowest_rib_pair_views": 1,
                               "survey_edges_for_registration": 1, "existing_supports_replaced": 2,
                               "resulting_ribs": 4},
        "evidence": [
            {"url": "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/general/img_0331.jpg?itok=zaQ-8VEm",
             "local": "accessibility-photos/8b075340d5df448601.jpg",
             "observation": "The clearest pair of narrow downstand ribs is exposed below the street-facing slab."},
            {"url": "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/img_0332.jpg?itok=v323q2HS",
             "local": "accessibility-photos/26ae4ace9916cecfb7.jpg",
             "observation": "Corroborates the repeating paired supports above the entry; vehicles and trees obscure the lowest supports."},
            {"url": "https://www.berkeley.edu/wp-content/uploads/2024/04/etcheverry.jpg",
             "local": "photo-reference/17e3610245c69379.jpg",
             "observation": "Oblique check of balcony projection and the separate approach-side canopy."},
            {"url": "https://www.openstreetmap.org/way/24024292",
             "local": "ground-photo-campus-v19-verified/Rebuilt/geometry/manifest.json",
             "observation": "Uses the existing survey-aligned south edge and V19 assembled origin."},
        ],
        "limitations": [
            "Each 0.38 m packed support becomes two 0.14 m ribs with a 0.10 m gap. Widths and gap are visual estimates.",
            "Symmetry supplies the opposite pair where foliage partly obscures the lowest level. The original height and projection are inherited from V19.",
            "Photo reference only. Studio rendering and runtime were not exercised.",
        ],
        "verification": verify(origin),
        "merge_spec": {"key": "campus-184", "baseline": str(BASE), "patch": str(PATCH),
                       "patch_sha256": checksum(PATCH), "nodes": "^Etcheverry-South-Entrance-Canopy$"},
    }
    assert checksum(BASE) == BASE_SHA
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt["verification"], indent=2))


if __name__ == "__main__":
    main()
