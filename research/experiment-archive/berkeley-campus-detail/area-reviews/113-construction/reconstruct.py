"""Build one mergeable, visual-only Pimentel Hall replay against campus v14."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from benchmark_native import geometry_columns, once
from merge_checked_native import (
    apply_layout, field, folder_body, group_bytes, index_layout, layout, open_mapping,
    packed_group, scoped_ids, serialized, write_with_edits,
)
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

HERE = Path(__file__).resolve().parent
BASE = once(HERE.parents[1] / "ground-photo-campus-v14-verified").resolve()
CANDIDATE = HERE / "Pimentel Hall - candidate.rbxlx"
FEATURE = "w24024504"
HOST = "r01_c06_w24024504_0_0_0_building"
ROOF = HOST + "-roof-finish"
WALL = HOST + "-wall-finish"
ORIGIN = np.array([783.0683062573597, 57., 405.1282866519269])
SCALE = .28
SURVEYS = Path(".cache/return-roofs-campus")
PATTERN = r"^(?:facade|cornice|trim)-w24024504-"


def payload(raw):
    folder = ET.fromstring(raw)
    return base64.b64decode("".join(s.text for s in folder.iterfind(
        "./Item/Properties/string[@name='Value']")), validate=True)


def group(key, blob):
    root = ET.Element("root")
    put_bytes(root, key, blob)
    return ET.tostring(root[0], encoding="utf-8")


def positions(info, blob):
    return (geometry_columns(info, blob)[0].astype(float) + info["center"]) * SCALE + ORIGIN


def xyz(xz, y):
    x, z = np.asarray(xz).T
    return np.stack((x, np.broadcast_to(y, np.shape(x)), z), axis=-1)


def hits(triangles, points):
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = (b-a)[:, [0, 2]], (c-a)[:, [0, 2]]
    determinant = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
    good = abs(determinant) > 1e-9
    d = points[:, None, :] - a[good][:, [0, 2]]
    u, v, determinant = u[good], v[good], determinant[good]
    s = (d[..., 0]*v[:, 1] - d[..., 1]*v[:, 0]) / determinant
    t = (u[:, 0]*d[..., 1] - u[:, 1]*d[..., 0]) / determinant
    height = a[good, 1] + s*(b-a)[good, 1] + t*(c-a)[good, 1]
    inside = (s >= -1e-5) & (t >= -1e-5) & (s+t <= 1+1e-5)
    return np.where(inside, height, -np.inf).max(axis=1)


def basis(points):
    x, z = ((points - [965, 220]) / 15).T
    return np.column_stack([x**i*z**(j-i) for j in range(5) for i in range(j+1)])


class Mesh:
    def __init__(self):
        self.faces, self.uv, self.colors = [], [], []

    def tri(self, face, color, uv=((0, 0), (0, 0), (0, 0))):
        self.faces.append(face)
        self.colors.append((*color, 255))
        self.uv.append(uv)

    def quad(self, a, b, c, d, color, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
        self.tri((a, b, c), color, (uv[0], uv[1], uv[2]))
        self.tri((a, c, d), color, (uv[0], uv[2], uv[3]))

    def pack(self, old, maps):
        face = np.asarray(self.faces)
        cross = np.cross(face[:, 1]-face[:, 0], face[:, 2]-face[:, 0])
        length = np.linalg.norm(cross, axis=1)
        assert length.min() > 1e-8 and len(face) <= 20000
        normals = np.repeat((cross / length[:, None])[:, None], 3, axis=1)
        colors = np.repeat(np.asarray(self.colors, dtype="u1")[:, None], 3, axis=1)
        local = (face - ORIGIN) / SCALE - old["center"]
        blob, counts = pack_corners([(local, "<f4"), (normals, "<f4"),
                                     (np.asarray(self.uv), "<f4"), (colors, "u1")])
        info = {**old, "counts": counts, "faces": len(face), "maps": maps}
        assert np.max(abs(positions(info, blob) - face)) < .0001
        return info, blob


def roof_mesh(outline, fit):
    middle = outline.mean(axis=0)
    roof = Mesh()
    rings = [middle + fraction*(outline-middle) for fraction in np.linspace(.1, 1, 10)]
    rings = [xyz(ring, fit(ring)) for ring in rings]
    center = xyz(middle, fit(middle[None])[0])
    for i in range(len(outline)):
        nxt = (i+1) % len(outline)
        roof.tri((center, rings[0][nxt], rings[0][i]), (98, 91, 86))
        for inner, outer in zip(rings, rings[1:]):
            roof.quad(inner[i], inner[nxt], outer[nxt], outer[i], (98, 91, 86))
    return roof


def outline_segments(polygon, entry, axis):
    perimeter = []
    for left, right in zip(polygon, np.roll(polygon, -1, axis=0)):
        start, end = (np.array([left, right]) - entry) @ axis
        cuts = [0., 1.]
        near = min(np.linalg.norm(left-entry), np.linalg.norm(right-entry)) < 2.
        if near and abs(end-start) > 1e-8:
            for boundary in (-1.0, 1.0):
                alpha = (boundary-start)/(end-start)
                if 0 < alpha < 1:
                    cuts.append(alpha)
        for a, b in zip(sorted(cuts), sorted(cuts)[1:]):
            p, q = left+a*(right-left), left+b*(right-left)
            opening = near and np.linalg.norm((p+q)/2-entry) < 2. and abs(((p+q)/2-entry) @ axis) < 1.
            perimeter.append((p, q, opening))
    return perimeter


def geometry(old_roof, packed_roof, primary, reference, approach):
    roof_xyz = positions(old_roof, packed_roof)
    polygon = np.unique(roof_xyz[..., [0, 2]].reshape(-1, 2), axis=0)
    delta = polygon - polygon.mean(axis=0)
    polygon = polygon[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
    entry = polygon[np.linalg.norm(polygon - [954.956, 231.201], axis=1).argmin()]
    assert np.linalg.norm(entry - [954.956, 231.201]) < .04
    index = np.argmin(np.linalg.norm(polygon-entry, axis=1))
    axis = polygon[(index+1) % len(polygon)] - polygon[index-1]
    axis /= np.linalg.norm(axis)
    out = np.array([axis[1], -axis[0]])
    perimeter = outline_segments(polygon, entry, axis)
    opening = [(p, q) for p, q, cut in perimeter if cut]
    assert len(opening) >= 2
    assert all(np.allclose(a[1], b[0]) for a, b in zip(opening, opening[1:]))
    front = np.array([opening[0][0], *(q for _, q in opening)])
    front_x = (front-entry) @ axis
    assert np.allclose(front_x[[0, -1]], [-1., 1.])
    outside = front + .16*out
    grade = hits(approach, outside)
    assert np.all(np.isfinite(grade)), grade
    sill = float(np.median(grade))
    head = sill + 2.65
    assert np.ptp(grade) < .30, grade

    co = np.linalg.lstsq(basis(primary[:, :2]), primary[:, 2], rcond=None)[0]
    def fit(points):
        return np.clip(basis(points) @ co, primary[:, 2].min(), primary[:, 2].max())

    def cap(points):
        return np.maximum(112.6, fit(points) + .13)

    wall, entry_mesh = Mesh(), Mesh()
    white = (255, 255, 255)
    contour = []
    for p, q, opening_cut in perimeter:
        count = int(np.ceil(np.linalg.norm(q-p)/.35))
        strip = np.linspace(p, q, count+1)
        contour.extend(strip[:-1])
        for a, b in zip(strip, strip[1:]):
            top_a, top_b = cap(np.array([a, b]))
            low = head if opening_cut else 106.36
            levels = np.linspace(low, min(top_a, top_b), int(np.ceil((min(top_a, top_b)-low)/.35))+1)
            for y0, y1 in zip(levels, levels[1:]):
                wall.quad(xyz(b, y0), xyz(a, y0), xyz(a, y1), xyz(b, y1), white)
            # A dark coping joins the wall and roof exactly along the same sampled perimeter.
            roof_a, roof_b = fit(np.array([a, b]))
            entry_mesh.quad(xyz(a, levels[-1]-.012), xyz(b, levels[-1]-.012),
                            xyz(b, top_b), xyz(a, top_a), (94, 54, 51))
            entry_mesh.quad(xyz(a, top_a), xyz(b, top_b), xyz(b, roof_b), xyz(a, roof_a),
                            (82, 52, 49))

    def point(x, y, depth):
        return xyz(entry + axis*x - out*depth, y)

    def panel(x0, x1, y0, y1, depth, color):
        a, b, c, d = (point(x0, y0, depth), point(x1, y0, depth),
                      point(x1, y1, depth), point(x0, y1, depth))
        entry_mesh.quad(b, a, d, c, color)

    depth = .57
    back = [point(x, sill, depth) for x in front_x]
    front_floor = xyz(front, np.minimum(grade, sill)-.025)
    for i in range(len(front)-1):
        # The visual threshold is within the host perimeter, with its ground edge submerged.
        entry_mesh.quad(front_floor[i+1], front_floor[i], back[i], back[i+1], (120, 115, 108))
        entry_mesh.quad(xyz(front[i], head), xyz(front[i+1], head),
                        xyz(back[i+1][[0, 2]], head), xyz(back[i][[0, 2]], head), (79, 68, 62))
    for i in (0, -1):
        a, b = front_floor[i], back[i]
        entry_mesh.quad(a, b, xyz(b[[0, 2]], head), xyz(a[[0, 2]], head), (108, 55, 44))

    frame = (43, 40, 37)
    panel(-1, 1, sill, head, depth, frame)
    for lo, hi in ((-.89, -.045), (.045, .89)):
        panel(lo+.045, hi-.045, sill+.98, sill+2.04, depth-.016, (61, 69, 65))
        panel(lo+.045, hi-.045, sill+.12, sill+.89, depth-.016, (49, 53, 50))
    panel(-.89, .89, sill+2.17, head-.085, depth-.016, (70, 77, 69))
    for x in (-.135, .065):
        panel(x, x+.07, sill+.97, sill+1.01, depth-.036, (143, 123, 90))

    roof = roof_mesh(np.asarray(contour), fit)
    return roof, wall, entry_mesh, {
        "osm_entrance_node": 12646824189, "approach_way": "w1365655613",
        "entry_anchor_east_south_m": entry.tolist(), "opening_width_m": 2.,
        "opening_height_above_sill_m": 2.65, "recess_depth_m": depth,
        "approach_probe_east_south_m": outside.tolist(),
        "approach_top_elevations_m": grade.tolist(), "sill_elevation_m": sill,
        "threshold_front_under_probe_m": (grade-front_floor[:, 1]).tolist(),
        "wall_footprint_vertices": len(polygon), "wall_roof_shared_perimeter_stations": len(contour),
        "roof_surface_elevation_range_m": [float(np.min(np.asarray(roof.faces)[..., 1])),
                                           float(np.max(np.asarray(roof.faces)[..., 1]))],
    }


def validate_output(base, candidate, edits, meshes, removed):
    old_at = new_at = 0
    for start, end, data in sorted(edits):
        common = start-old_at
        for offset in range(0, common, 4 << 20):
            size = min(4 << 20, common-offset)
            assert base[old_at+offset:old_at+offset+size] == candidate[new_at+offset:new_at+offset+size]
        new_at += common
        assert candidate[new_at:new_at+len(data)] == data
        old_at, new_at = end, new_at+len(data)
    assert len(base)-old_at == len(candidate)-new_at
    for offset in range(0, len(base)-old_at, 4 << 20):
        size = min(4 << 20, len(base)-old_at-offset)
        assert base[old_at+offset:old_at+offset+size] == candidate[new_at+offset:new_at+offset+size]

    original = field(base, "manifest")[2]
    result = field(candidate, "manifest")[2]
    rows = {r["key"]: r for r in result["meshes"]}
    touched = {r["key"] for r, _ in meshes}
    assert [r for r in original["meshes"] if r["key"] not in touched] == [
        r for r in result["meshes"] if r["key"] not in touched]
    for info, blob in meshes:
        assert rows[info["key"]] == info
        assert payload(group_bytes(candidate, "Geometry", info["key"])) == blob
    assert result["triangles"] == sum(r["faces"] for r in result["meshes"])
    changes = scoped_ids(index_layout(layout(base)), candidate, PATTERN)
    assert set(changes) == set(removed) and all(new is None for _, new in changes.values())


def main():
    with open_mapping(BASE) as base:
        lo, hi, meta = field(base, "manifest")
        assert meta["metersPerStud"] == SCALE
        hosts = {r["node"]: r for r in meta["meshes"] if r["node"] in (ROOF, WALL)}
        roof_prior, wall_prior = hosts[ROOF], hosts[WALL]
        raw_roof = payload(group_bytes(base, "Geometry", roof_prior["key"]))
        approach_rows = [r for r in meta["meshes"] if r["node"] in (
            "Collision-r01_c06_concrete_2",
            "Collision-r01_c06_ground_campbell_fragment_3",
        )]
        assert len(approach_rows) == 2 and all(row["walkable"] for row in approach_rows)
        approach = np.concatenate([positions(r, payload(group_bytes(base, "Geometry", r["key"])))
                                   for r in approach_rows])
        surveys = {part: np.load(SURVEYS / f"{FEATURE}-{part}.npy")
                   for part in ("primary", "reference")}
        roof, wall, entry, contact = geometry(roof_prior, raw_roof, *surveys.values(), approach)

        # One photographed relief tile, sampled from the wall beside the entrance.
        tile = Image.open(HERE / "odac-west.jpg").convert("RGBA").transform(
            (128, 128), Image.Transform.QUAD, (852, 174, 854, 239, 945, 242, 944, 175),
            Image.Resampling.BICUBIC)
        pixels = tile.tobytes()
        photo_key = sha256(str(tile.size).encode() + pixels).hexdigest()
        assert photo_key not in meta["images"]
        entry_key = "pimentel-west-entry"
        assert not any(r["key"] == entry_key for r in meta["meshes"])
        meshes = [roof.pack(roof_prior, {}), wall.pack(wall_prior, {"ColorMap": photo_key}),
                  entry.pack({**wall_prior, "node": HOST + "-west-entry-and-coping", "key": entry_key}, {})]
        comparisons = {}
        for part, samples in surveys.items():
            old = hits(positions(roof_prior, raw_roof), samples[:, :2])
            new = hits(positions(*meshes[0]), samples[:, :2])
            eligible = np.isfinite(old)
            assert np.array_equal(eligible, np.isfinite(new))
            actual = samples[eligible, 2]
            before, after = abs(actual-old[eligible]), abs(actual-new[eligible])
            comparisons[part] = {
                "cells": len(actual), "baseline_mae_m": float(before.mean()),
                "candidate_mae_m": float(after.mean()), "baseline_p90_m": float(np.quantile(before, .9)),
                "candidate_p90_m": float(np.quantile(after, .9)),
            }
            assert after.mean() < before.mean() and np.quantile(after, .9) < np.quantile(before, .9)

        edits = []
        for info, blob in meshes[:2]:
            a, b = packed_group(base, "Geometry", info["key"])
            edits.append((a, b, group(info["key"], blob)))
        insert_mesh = folder_body(base, "Geometry")
        edits.append((insert_mesh, insert_mesh, group(entry_key, meshes[-1][1])))
        insert_image = folder_body(base, "Images")
        edits.append((insert_image, insert_image, group(photo_key, pixels)))
        replacements = {r["key"]: r for r, _ in meshes}
        meta["meshes"] = [replacements.get(r["key"], r) for r in meta["meshes"]] + [meshes[-1][0]]
        meta["triangles"] = sum(row["faces"] for row in meta["meshes"])
        meta["images"][photo_key] = list(tile.size)
        edits.append((lo, hi, serialized(meta)))

        existing = index_layout(layout(base))
        removed = {key: (value, None) for key, value in existing.items()
                   if value[1].get("feature") == FEATURE}
        assert len(removed) == 48 and all(key.startswith(("facade-", "cornice-", "trim-")) for key in removed)
        edits.extend(apply_layout(base, removed))

        write_with_edits(base, CANDIDATE, edits)
        with open_mapping(CANDIDATE) as candidate:
            validate_output(base, candidate, edits, meshes, removed)
            assert payload(group_bytes(candidate, "Images", photo_key)) == pixels
            candidate_sha = sha256(candidate).hexdigest()
        assert all(v["candidate_mae_m"] < v["baseline_mae_m"] for v in comparisons.values())
        receipt = {
            "status": "validated", "key": "113-pimentel", "feature_id": FEATURE, "tile": "r01_c06",
            "base": str(BASE), "base_sha256": sha256(base).hexdigest(),
            "baseline": str(BASE), "candidate": str(CANDIDATE), "candidate_sha256": candidate_sha,
            "patch": str(CANDIDATE), "patch_sha256": candidate_sha,
            "nodes": "^" + HOST + "(-(roof-finish|wall-finish|west-entry-and-coping))$",
            "placements": PATTERN,
            "mesh_changes": [{"node": i["node"], "key": i["key"], "faces": i["faces"],
                              "geometry_sha256": sha256(blob).hexdigest()} for i, blob in meshes],
            "added_image_key": photo_key,
            "removed_recipe_ids": sorted(removed),
            "source_references": {
                "campus_directory_photo": "https://www.berkeley.edu/wp-content/uploads/2024/04/pimentel.jpg",
                "campus_directory_archive": "build/berkeley-campus-detail/photo-reference/b3b489267b507eab.jpg",
                "accessibility_archive": "build/berkeley-campus-detail/accessibility-source/pimentel-hall.html",
                "west_entrance_photo": "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-2/buildings-2/Pimentel-Building.jpg?itok=HJM2UPie",
                "west_photo_sha256": sha256((HERE / "odac-west.jpg").read_bytes()).hexdigest(),
                "overview_photo": "https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/general/pimentel_2_0.jpg?itok=C00I6o6_",
                "archived_osm": ".cache/osm/a34cccfeb0fa9cfd8466a8b1.json",
                "roof_surveys": {part: str(SURVEYS / f"{FEATURE}-{part}.npy") for part in surveys},
                "historic_comparison": "build/berkeley-campus-detail/area-reviews/07/review.json",
            },
            "geometric_observations": [
                "Rounded, continuous red molded tile exterior; photographic relief tile sampled beside door.",
                "West doorway has red recessed returns, flat soffit, paired dark glazed leaves and transom.",
                "Archived LiDAR supports low relief over a broad shallow roof; fourth-order fit tessellated to measured boundary.",
            ],
            "physical_contact": {**contact, "native_approach_keys": [r["key"] for r in approach_rows],
                                 "collision_policy": "Existing closed building collision preserved byte-for-byte."},
            "verification": {"roof_vertical_rays": comparisons,
                             "unchanged_xml_spans_byte_equal": True,
                             "packed_target_geometry_and_image_readback": True,
                             "out_of_scope_native_rows_and_recipes_equal": True},
            "held_details": [
                "The southwest door near Latimer was reconstructed. The other west entrance was held because packed approach samples varied by about 1 m across its opening.",
                "Other doors, signage and hardware dimensions lack registered controls.",
                "Door recess is exterior-only; existing collision blocks interior entry.",
                "Tile repeats from one source sample and exact unit dimensions are estimated.",
                "No Studio runtime or visual check."],
        }
        (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"roof": comparisons, "contact": contact, "candidate_sha256": candidate_sha}, indent=2))


if __name__ == "__main__":
    main()
