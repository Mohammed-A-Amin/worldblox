"""Build and verify the w621412774 native patch on the frozen v14 campus."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely
import trimesh

from benchmark_native import geometry_columns, once, read, virtual_blobs
from merge_checked_native import (
    additions, field, group_bytes, open_mapping, packed_group, serialized,
    write_with_edits,
)
from stadium_refinement import slab
from worldblox.studio import put_bytes
from worldblox.studio_preview import EXTENT_LIMIT, TRIANGLE_LIMIT, pack_corners

SITE = Path("build/berkeley-campus-detail")
BASE = SITE / "ground-photo-campus-v14-verified"
OUT = Path(__file__).resolve().parent
PREFIX = "r03_c10_r1734979.0_special-stadium-press-"
SCOPE = r"^r03_c10_r1734979\.0_special-stadium-press-(glazing|mullions|roof)$"
ARCHITECT = "https://studios.com/fr/uc-berkeley-memorial-stadium-and-simpson-center.html"
ARTICLE = "https://www.architecturalrecord.com/articles/7552-california-memorial-stadium-and-simpson-center-for-student45athlete-high-performance"
IMG = "https://studios.imgix.net/img/gallery-images/assets/uploads/"
COLORS = {
    "lower": (57, 78, 93), "upper": (75, 96, 107), "frame": (99, 110, 112),
    "belt": (86, 100, 109), "roof": (178, 184, 179), "roof_edge": (92, 105, 114),
    "soffit": (155, 151, 132),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode(mapping, row):
    xml = group_bytes(mapping, "Geometry", row["key"])
    blob = virtual_blobs(ET.fromstring(b"<root>" + xml + b"</root>"))[row["key"]]
    return geometry_columns(row, blob)


def rgba(srgb):
    srgb = np.asarray(srgb) / 255
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    return np.r_[np.rint(255 * linear).astype("u1"), np.uint8(255)]


def paint(mesh, color):
    return mesh.triangles, np.broadcast_to(rgba(COLORS[color]), (len(mesh.faces), 4))


def packed(row, positions, normals, uv, colors):
    assert len(positions) <= TRIANGLE_LIMIT
    assert np.ptp(positions.reshape(-1, 3), axis=0).max() <= EXTENT_LIMIT
    face_colors = np.broadcast_to(colors[:, None], (*positions.shape[:2], 4))
    payload, counts = pack_corners(
        list(zip((positions, normals, uv, face_colors), ("<f4", "<f4", "<f4", "u1"), strict=True))
    )
    parent = ET.Element("Geometry")
    put_bytes(parent, row["key"], payload)
    return dict(row, counts=counts, faces=len(positions)), ET.tostring(parent[0]), payload


def pack_shell(row, solids, scale):
    triangles = np.concatenate([triangles for triangles, _ in solids])
    colors = np.concatenate([colors for _, colors in solids])
    positions = triangles / scale - row["center"]
    normals = trimesh.unitize(np.cross(positions[:, 1] - positions[:, 0],
                                       positions[:, 2] - positions[:, 0]))
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
    uv = np.zeros((*positions.shape[:2], 2))
    return packed(row, positions, np.repeat(normals[:, None], 3, axis=1), uv, colors)


def outline(roof, elevation):
    top = roof[np.isclose(roof[:, :, 1], elevation, rtol=0, atol=.001).all(axis=1)]
    polygon = shapely.union_all([shapely.Polygon(face[:, [0, 2]]) for face in top])
    assert polygon.is_valid and polygon.geom_type == "Polygon" and not polygon.interiors
    return shapely.orient_polygons(polygon)


def inset(corners, inward, depths):
    previous = np.roll(inward, 1, axis=0)
    distances = np.broadcast_to(depths, len(corners))
    shifts = np.linalg.solve(np.stack((previous, inward), axis=1),
                             np.column_stack((np.roll(distances, 1), distances))[..., None])
    return corners + shifts[..., 0]


def ribbon(outer, inner, low, high):
    section = shapely.Polygon(outer, [inner])
    assert section.is_valid and section.area > 0
    solid = slab(section, low, high, (255, 255, 255))
    assert solid.is_watertight and solid.is_winding_consistent and solid.volume > 0
    return solid


def frame_members(corners, low, high, colors):
    members = []
    bays = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        length = np.linalg.norm(b - a)
        along = (b - a) / length
        count = max(1, round(length / 2.15))
        bays.append(count)
        for fraction in (np.arange(count) + .5) / count:
            x, z = a + (b - a) * fraction
            transform = np.eye(4)
            transform[:3, 0] = [along[0], 0, along[1]]
            transform[:3, 2] = [-along[1], 0, along[0]]
            transform[:3, 3] = [x, (low + high) / 2, z]
            members.append(trimesh.creation.box((.072, high - low, .09), transform=transform))
    colors.append(paint(trimesh.util.concatenate(members), "frame"))
    return bays


def shell(polygon, floor_top, eave, field_center):
    corners = np.asarray(polygon.exterior.coords[:-1])
    next_corner = np.roll(corners, -1, axis=0)
    edges = next_corner - corners
    lengths = np.linalg.norm(edges, axis=1)
    inward = np.column_stack((-edges[:, 1], edges[:, 0])) / lengths[:, None]
    direction = field_center - np.asarray(polygon.centroid.coords[0])
    field_side = -inward @ (direction / np.linalg.norm(direction)) > .66
    assert int(field_side.sum()) == 5
    assert 105 < lengths[field_side].sum() < 125

    height = eave - floor_top
    fascia_low = floor_top + .445 * height
    fascia_high = floor_top + .555 * height
    fascia_depth = np.where(field_side, .18, .04)
    fascia_outer = inset(corners, inward, fascia_depth)
    fascia_inner = inset(corners, inward, np.where(field_side, 1.31, .27))
    belt = ribbon(fascia_outer, fascia_inner, fascia_low, fascia_high)
    glazing, trim = [], [paint(belt, "belt")]
    checks = {}
    for label, depth, low, high in (
        ("lower", np.where(field_side, .90, .13), floor_top - .012, fascia_low + .012),
        ("upper", np.where(field_side, 1.20, .16), fascia_high - .012, eave + .012),
    ):
        outer = inset(corners, inward, depth)
        inner = inset(corners, inward, depth + .045)
        solid = ribbon(outer, inner, low, high)
        ring = shapely.Polygon(outer, [inner])
        fascia_ring = shapely.Polygon(fascia_outer, [fascia_inner])
        assert polygon.covers(shapely.Polygon(outer))
        assert ring.difference(fascia_ring).area < 1e-6
        glazing.append(paint(solid, label))
        bays = frame_members((outer + inner) / 2, low, high, trim)
        checks[label] = {
            "field_setback_m": float(depth[field_side][0]), "opaque_glazing_shell_depth_m": .045,
            "elevation_assembled_m": [low, high], "field_side_bays": int(np.array(bays)[field_side].sum()),
            "fascia_contact_plan_area_m2": ring.intersection(fascia_ring).area,
        }
    return glazing, trim, {
        "field_eave_edge_length_m": float(lengths[field_side].sum()),
        "fascia_elevation_assembled_m": [fascia_low, fascia_high],
        "fascia_field_setback_m": .18,
        "glass_insertion_at_host_slabs_and_fascia_m": .012,
        "glazing": checks,
    }


def lidar_report(polygon, origin):
    paths = Path("build/wall-observability")
    edges = read(paths / "edges.json")["features"]
    core = polygon.buffer(-1)
    results = {}
    for name in ("primary_lidar", "evaluation_only_lidar"):
        uses = set()
        with np.load(paths / f"{name}.npz") as archive:
            for key in archive.files:
                if not key.startswith("r1734979-"):
                    continue
                edge = edges[key]
                data = archive[key]
                xy = (np.array(edge["start"]) + data[:, 0, None] * edge["axis"]
                      + data[:, 1, None] * edge["outward"] - origin[[0, 2]])
                eligible = shapely.contains_xy(core, *xy.T) & (data[:, 2] > 150)
                points = np.column_stack((xy[eligible], data[eligible, 2])).round(2)
                uses.update(map(tuple, points.tolist()))
        heights = np.asarray(sorted(uses))[:, 2]
        assert len(heights) > 50
        results[name] = {
            "archive": str(paths / f"{name}.npz"), "unique_points_rounded_to_cm": len(heights),
            "navd88_m_p10_p50_p90_p100": np.quantile(heights, [.1, .5, .9, 1]).tolist(),
        }
    return results


def compare_untouched(base, candidate, edits):
    cursor = delta = 0
    left = memoryview(base)
    right = memoryview(candidate)
    try:
        for start, end, block in [*sorted(edits), (len(base), len(base), b"")]:
            assert left[cursor:start] == right[cursor + delta:start + delta]
            assert right[start + delta:start + delta + len(block)] == block
            delta += len(block) - (end - start)
            cursor = end
        assert len(candidate) == len(base) + delta
    finally:
        left.release()
        right.release()


def build():
    source = once(BASE).resolve()
    candidate = OUT / "Memorial Stadium Press Box Candidate.rbxlx"
    origin = np.array(read(BASE / "Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"])
    with open_mapping(source) as base:
        start, end, before = field(base, "manifest")
        manifest = deepcopy(before)
        rows = {r["node"].removeprefix(PREFIX): r for r in manifest["meshes"]
                if r["node"].startswith(PREFIX)}
        assert set(rows) == {"floor", "glazing", "mullions", "roof", "supports"}
        scale = manifest["metersPerStud"]
        assert scale == .28
        roof_pos, roof_n, roof_uv, _ = decode(base, rows["roof"])
        roof_world = (roof_pos + rows["roof"]["center"]) * scale
        floor = (decode(base, rows["floor"])[0] + rows["floor"]["center"]) * scale
        pitch, = [r for r in manifest["meshes"] if r["node"].endswith("stadium-pitch")]
        pitch_pos = decode(base, pitch)[0].reshape(-1, 3)
        field_center = (np.unique(pitch_pos, axis=0).mean(0) + pitch["center"])[[0, 2]] * scale
        top, eave, floor_top = roof_world[:, :, 1].max(), roof_world[:, :, 1].min(), floor[:, :, 1].max()
        polygon = outline(roof_world, top)
        floor_outline = outline(floor, floor_top)
        assert floor_outline.symmetric_difference(polygon).area < .001
        archive = lidar_report(polygon, origin)
        glass, trim, observations = shell(polygon, floor_top, eave, field_center)
        roof_colors = np.array([rgba(COLORS["roof" if y > .99 else "soffit" if y < -.99 else "roof_edge"])
                                for y in roof_n[:, 0, 1]])
        patches = {
            "roof": packed(rows["roof"], roof_pos, roof_n, roof_uv, roof_colors),
            "glazing": pack_shell(rows["glazing"], glass, scale),
            "mullions": pack_shell(rows["mullions"], trim, scale),
        }
        edits = []
        for name, (row, block, _) in patches.items():
            edits.append((*packed_group(base, "Geometry", row["key"]), block))
            rows[name].update(row)
        manifest["triangles"] = sum(row["faces"] for row in manifest["meshes"])
        edits.append((start, end, serialized(manifest)))
        write_with_edits(base, candidate, edits)
        with open_mapping(candidate) as out:
            compare_untouched(base, out, edits)
            actual = field(out, "manifest")[2]
            assert actual == manifest
            for name, (row, _, payload) in patches.items():
                pos, normals, uv, colors = decode(out, row)
                for channel, expected in zip((pos, normals, uv, colors), geometry_columns(row, payload)):
                    np.testing.assert_array_equal(channel, expected)
                assert np.isfinite(pos).all() and np.isfinite(uv).all()
                assert np.allclose(np.linalg.norm(normals, axis=-1), 1)
                assert (colors[:, :, 3] == 255).all()
                if name == "roof":
                    for channel, expected in zip((pos, normals, uv), (roof_pos, roof_n, roof_uv)):
                        np.testing.assert_array_equal(channel, expected)
                else:
                    assert row["walkable"] is False
                    verts = (pos.reshape(-1, 3) + row["center"]) * scale
                    assert shapely.contains_xy(polygon, verts[:, 0], verts[:, 2]).all()
            _, new_groups, new_images, selected = additions(
                deepcopy(before), before, actual, base, base, out, {"key": "127", "nodes": SCOPE}
            )
            assert len(selected) == 3 and not new_groups and not new_images

    patch_sha = sha(candidate)
    base_sha = sha(source)
    source_files = [
        ("press-bowl-dusk.jpg", IMG + "UC_Berkeley_CMS_Full_Width_New_Press_Box_1.jpg?w=1500&q=85"),
        ("press-field.jpg", IMG + "UC_Berkeley_CMS_Half_Width_Stadiam_bowl_and_press_box.jpg?w=1500&q=85"),
        ("press-campus.jpg", IMG + "UC_Berkeley_CMS_Full_Width_New_2_Acre_Plaza.jpg?w=1500&q=85"),
        ("design-8.webp", ARTICLE),
    ]
    receipt = {
        "status": "verified_offline_native_readback", "feature_id": "w621412774",
        "base_path": str(source), "base_sha256": base_sha,
        "candidate_path": str(candidate), "candidate_sha256": patch_sha,
        "merge_spec": {"key": "127-press-box", "baseline": str(source), "patch": str(candidate),
                       "patch_sha256": patch_sha, "nodes": SCOPE},
        "affected_meshes": selected, "affected_nodes": [r["node"] for r in selected],
        "affected_recipe_keys": [r["key"] for r in selected],
        "affected_facade_placement_keys": [],
        "sources": {
            "architect_project": ARCHITECT, "architectural_record_section_image": ARTICLE,
            "mapped_plan": "https://www.openstreetmap.org/way/621412774",
            "local_ownership_evidence": str(SITE / "area-reviews/16/review.json"),
            "visual_evidence": [{"file": name, "source": url, "sha256": sha(OUT / name)}
                                for name, url in source_files],
            "archived_lidar": archive,
            "lidar_filter": "Stadium relation edge-strip returns >150 m NAVD88 within a 1 m eroded mapped outline; deduplicated at centimeter precision. Returns include different surfaces and do not identify the main eave plane or justify a collision height change.",
        },
        "observations": {
            "photo": "Jim Simmons's dusk image and Tim Griffith's bowl photo show two stacked glazing bands, a dark sill and a projecting belt below the upper band. The HNTB/STUDIOS sectional rendering identifies the University Club above the press level. The plaza photograph shows a separate exterior truss and canopy.",
            "roof_span_and_profile": "Kept the mapped faceted arc, walkable roof top, soffit elevation and mesh positions. Recolored the fascia and soffit independently and recovered the field-side eave reveal by recessing the glazing inside the existing roof footprint.",
            "roof_plan_area_m2": polygon.area, "roof_top_navd88_m": top + origin[1],
            "roof_soffit_navd88_m": eave + origin[1], "floor_top_navd88_m": floor_top + origin[1],
            "section": observations,
        },
        "physical_contact": "Both watertight opaque glazing ribbons intersect the belt across their full plan ring. The lower glazing embeds 12 mm into the floor and the upper embeds 12 mm into the roof soffit. Existing roof collider positions, normals, winding and walkability were verified equal. Existing floor and support geometry is byte-identical. All new facade faces fit within the existing footprint and remain noncolliding.",
        "verification": {
            "exact_byte_comparison": "All spans outside the manifest JSON and three selected native Geometry folders match the frozen source byte for byte.",
            "native_readback": "Read back manifest and three payloads, checked faces, positions, normals, UVs, opacity, footprint bounds, triangle budget and collision flags.",
            "merge_selection": "merge_checked_native.additions dry run selected exactly three replacements on existing nodes. No new keys or images.",
            "untouched_mesh_chunks": len(manifest["meshes"]) - len(selected),
        },
        "held": [
            "Exact glazing setbacks, intermediate level datum, mullion spacing and frame depth are photo-guided estimates.",
            "Campus-side balcony trusses, field-end trusses, stadium lights, roof equipment and independently measured roof slope are held. Studio appearance was untested.",
        ],
    }
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"candidate": str(candidate), "sha256": patch_sha, "changes": selected,
                      "archived_lidar": archive, "contact": observations}, indent=2))


if __name__ == "__main__":
    build()
