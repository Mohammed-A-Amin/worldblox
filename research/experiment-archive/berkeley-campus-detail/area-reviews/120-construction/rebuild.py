"""Fit International House's photo-observed crown over its original collider."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
import trimesh

from benchmark_native import geometry_columns, once
from merge_checked_native import (
    field, group_bytes, open_mapping, packed_group, serialized, write_with_edits,
)
from native_davis_west import read_mesh_blob
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_node


PREFIX = "r04_c09_w1013176579_0_0_0"
COLLIDER = PREFIX + "_building"
VISUAL = PREFIX + "_seams"
HOST = "r04_c09_r945393.0_0_0_0_building-roof-finish"
PHOTOS = {
    "photo-reference/576b5b1b6e40ed0b.jpg": "https://www.berkeley.edu/wp-content/uploads/2020/07/IHouse.jpg",
    "accessibility-photos/152743fbbff393f0e7.jpg": "https://odac.berkeley.edu/wayfinding/campus-buildings/international-house",
    "accessibility-photos/631b0de2eb43800d26.jpg": "https://odac.berkeley.edu/wayfinding/campus-buildings/international-house",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def triangles(mapping, row, scale):
    key = row["key"]
    group = ET.fromstring(group_bytes(mapping, "Geometry", key))
    raw = read_mesh_blob(group, key)
    return (geometry_columns(row, raw)[0].astype(float) + row["center"]) * scale


def triangle_mesh(tri):
    points = tri.reshape(-1, 3)
    return trimesh.Trimesh(points, np.arange(len(points)).reshape(-1, 3), process=False)


def fit_visible_tower(original):
    points = np.unique(original.reshape(-1, 3), axis=0)
    floor, apex = np.min(points[:, 1]), np.max(points[:, 1])
    footprint = points[np.isclose(points[:, 1], floor), :][:, [0, 2]]
    outline = footprint[ConvexHull(footprint).vertices]
    center = outline.mean(axis=0)
    # Subdivide each original wall edge so the lower part uses the same outline.
    stations = np.concatenate([
        a + np.arange(4)[:, None] * (b - a) / 4
        for a, b in zip(outline, np.roll(outline, -1, axis=0), strict=True)
    ])
    vectors = stations - center
    directions = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    radius = np.linalg.norm(vectors, axis=1).min() - .11
    # The near-frontal ODAC photograph shows a cap roughly one-third as tall
    # as its diameter. Keep the observed native apex and fit that proportion.
    rise = .35 * (2 * radius)
    spring = apex - rise
    rings = [
        (stations, floor),
        (stations, spring - .17),
        (center + directions * radius, spring),
    ]
    for angle in np.linspace(0, np.pi / 2, 17, endpoint=False)[1:]:
        rings.append((center + directions * radius * np.cos(angle),
                      spring + rise * np.sin(angle)))
    n = len(stations)
    vertices = np.concatenate([np.column_stack((xz[:, 0], np.full(n, y), xz[:, 1]))
                               for xz, y in rings])
    vertices = np.vstack([vertices, [center[0], floor, center[1]],
                          [center[0], apex, center[1]]])
    bottom, top = len(vertices) - 2, len(vertices) - 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.extend([(bottom, i, j), (top, (len(rings)-1)*n+j, (len(rings)-1)*n+i)])
        for ring in range(len(rings) - 1):
            a, b = ring * n + i, ring * n + j
            faces.extend([(a, a+n, b), (b, a+n, b+n)])
    result = trimesh.Trimesh(vertices, faces, process=False)
    result.fix_normals()
    if not result.is_volume or result.area_faces.min() <= 1e-6:
        raise ValueError("Expected a closed, outward-facing tower with no degenerate faces")
    colors = np.tile(np.array([195, 188, 169, 255], dtype=np.uint8), (len(vertices), 1))
    colors[2*n:] = [187, 183, 169, 255]
    result.visual.vertex_colors = colors
    return result, stations, center, {
        "original_footprint_vertices": len(outline),
        "crown_center_scene_east_south_m": center.tolist(),
        "shaft_bottom_scene_y_m": float(floor),
        "spring_scene_y_m": float(spring),
        "apex_scene_y_m": float(apex),
        "crown_diameter_m": float(2 * radius),
        "crown_rise_m": float(rise),
    }


def verify_spans(before, after, edits):
    """Check every untouched byte in order and the native replacements exactly."""
    old_end = new_end = 0
    for old_start, stop, replacement in [*sorted(edits), (len(before), len(before), b"")]:
        span = old_start - old_end
        for offset in range(0, span, 4 << 20):
            size = min(span-offset, 4 << 20)
            a, b = old_end + offset, new_end + offset
            if before[a:a+size] != after[b:b+size]:
                raise ValueError("A byte outside the dome scope changed")
        new_end += span
        if after[new_end:new_end+len(replacement)] != replacement:
            raise ValueError("Native replacement did not survive serialization")
        new_end += len(replacement)
        old_end = stop
    if new_end != len(after):
        raise ValueError("Unexpected trailing candidate data")


def rebuild(base, output):
    pending = output.with_suffix(".pending")
    if output.exists() or pending.exists():
        raise FileExistsError(output)
    base_sha = digest(base)
    try:
        with open_mapping(base) as source:
            start, stop, manifest = field(source, "manifest")
            original_manifest = copy.deepcopy(manifest)
            scale = manifest["metersPerStud"]
            rows = {row["node"]: row for row in manifest["meshes"] if row["node"] in (VISUAL, COLLIDER, HOST)}
            visual, collider = rows[VISUAL], rows[COLLIDER]
            if (scale != .28 or not collider["walkable"] or visual["walkable"]
                    or source.find(b"if info.collisionProxy then") < 0):
                raise ValueError("Base is missing the expected native collision configuration")
            original = triangles(source, collider, scale)
            model, stations, center, measurements = fit_visible_tower(original)
            old_shape = triangle_mesh(original)
            inset = center + (stations - center) * .97
            heights = mesh_heights(old_shape, inset)
            if not np.isfinite(heights).all() or np.any(heights < measurements["spring_scene_y_m"] - 3):
                raise ValueError("Rebuilt shaft does not overlap the original tower")
            # Verify where the exterior shaft passes through the main roof's cutout,
            # including angular sectors that meet different roof elevations.
            host = triangle_mesh(triangles(source, rows[HOST], scale))
            outside = center + (stations - center) * 1.055
            adjacent = mesh_heights(host, outside)
            floor, spring = (measurements[key] for key in ("shaft_bottom_scene_y_m", "spring_scene_y_m"))
            if not np.isfinite(adjacent).all() or not np.all((adjacent > floor) & (adjacent < spring)):
                raise ValueError("Main roof elevations do not bracket the visible tower wall")
            arrays, images = ET.Element("Geometry"), ET.Element("Images")
            bounds = pack_node(np.eye(4), model, {"vertex_colors": model.visual.vertex_colors},
                               np.zeros(3), scale, arrays, images, manifest, VISUAL, visual["tile"])
            incoming = manifest["meshes"].pop()
            if len(bounds) != 1 or len(arrays) != 1 or len(images):
                raise ValueError("Expected a single native vertex-colored mesh")
            lo, hi = bounds[0]
            if np.any(lo < manifest["bounds"][0]) or np.any(hi > manifest["bounds"][1]):
                raise ValueError("Dome exceeded original campus bounds")
            key = visual["key"]
            incoming.update(key=key, walkable=False)
            arrays[0].find("Properties/string[@name='Name']").text = key
            manifest["meshes"][manifest["meshes"].index(visual)] = incoming
            collider["collisionProxy"] = True
            manifest["triangles"] = sum(row["faces"] for row in manifest["meshes"])
            geom_start, geom_stop = packed_group(source, "Geometry", key)
            edits = [(start, stop, serialized(manifest)),
                     (geom_start, geom_stop, ET.tostring(arrays[0], encoding="utf-8"))]
            write_with_edits(source, pending, edits)
            with open_mapping(pending) as candidate:
                verify_spans(source, candidate, edits)
                readback = field(candidate, "manifest")[2]
                if readback != manifest:
                    raise ValueError("Candidate manifest differs on readback")
                differences = {
                    a["node"] for a, b in zip(original_manifest["meshes"], readback["meshes"], strict=True)
                    if a != b
                }
                if differences != {VISUAL, COLLIDER}:
                    raise ValueError("Unexpected manifest node scope")
                old_collider = next(r for r in original_manifest["meshes"] if r["node"] == COLLIDER)
                if collider != {**old_collider, "collisionProxy": True}:
                    raise ValueError("Collider native properties changed")
                decoded = triangles(candidate, incoming, scale)
                error = np.abs(decoded - model.triangles).max()
                if error > .00002:
                    raise ValueError("Packed visual no longer matches authored geometry")
                if group_bytes(candidate, "Geometry", collider["key"]) != group_bytes(source, "Geometry", collider["key"]):
                    raise ValueError("Original collision geometry changed")
            contact = {
                "closed_outward_visual_volume": True,
                "shaft_shared_footprint_stations": len(stations),
                "interior_collider_probes": len(heights),
                "minimum_shaft_vertical_overlap_m": float(np.min(np.minimum(heights, spring) - floor)),
                "main_roof_probes_just_outside_shaft": len(adjacent),
                "adjacent_main_roof_elevation_scene_y_m": [float(adjacent.min()), float(adjacent.max())],
                "maximum_packed_coordinate_error_m": float(error),
            }
        candidate_sha = digest(pending)
        if digest(base) != base_sha:
            raise ValueError("Read-only base hash changed")
        os.link(pending, output)
        detail = base.resolve().parents[3]
        return {
            "status": "verified_native_candidate",
            "key": "120-ihouse-dome",
            "candidate_path": str(output.resolve()),
            "candidate_sha256": candidate_sha,
            "baseline_path": str(base.resolve()),
            "baseline_sha256": base_sha,
            "patch": str(output.resolve()),
            "patch_sha256": candidate_sha,
            "baseline": str(base.resolve()),
            "nodes": r"^r04_c09_w1013176579_0_0_0_(building|seams)$",
            "affected_nodes": [
                {"name": COLLIDER, "key": collider["key"], "change": "Set collisionProxy to hide old visual; payload and walkable flag identical."},
                {"name": VISUAL, "key": key, "change": "Replace seams with the closed noncolliding visual tower and dome."},
            ],
            "affected_recipe_keys": [],
            "placements": None,
            "target_feature_ids": ["r945393.0", "w1013176579"],
            "modified_feature_ids": ["w1013176579"],
            "source_references": [
                {"local": str(detail / path), "page": page, "sha256": digest(detail / path)}
                for path, page in PHOTOS.items()
            ],
            "geometry_reference": {
                "base_node": COLLIDER, "base_mesh_key": collider["key"],
                "roof_contact_node": HOST,
                "archived_review": str(detail / "area-reviews/20/review.json"),
                "observations": [
                    "The Berkeley and ODAC views show a pale rounded crown with a short shoulder and stepped masonry below.",
                    "The original packed crown rises irregularly and is nearly flat across much of its mapped footprint.",
                    "The closed elliptical profile preserves the packed apex and shaft footprint; rise comes from the photographed silhouette."
                ],
                **measurements,
            },
            "physical_contact": contact,
            "verification": {
                "native_xml": "Manifest and edited geometry parsed and decoded on readback.",
                "out_of_scope": "Every byte outside the native manifest and one visual Geometry group compared equal; all unrelated manifest rows and top-level values preserved except the aggregate triangle count.",
                "collision": "Original collider mesh bytes, dimensions, transform and walkable flag preserved. Existing runtime collisionProxy hides it; rebuilt visual is noncolliding.",
                "visual_faces": incoming["faces"],
                "studio": "Unrun per task scope.",
            },
            "held_details": [
                "Entrance arch and winding access ramp held because the view and native entry placement do not establish the arch's measured location, opening geometry, or tie-in to the approach.",
                "Tower arch openings and stepped masonry returns are visible in the photos. Their dimensions, alignment and backing surfaces were not resolved. The preserved footprint drives the lower shaft.",
                "The archived roof probes summarize prior fit. The constructed crown is a photo-proportion fit to the packed footprint and apex, without a new LiDAR residual benchmark."
            ],
        }
    finally:
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_folder", type=Path)
    parser.add_argument("output_folder", type=Path)
    args = parser.parse_args()
    output = args.output_folder / "international-house-dome-candidate.rbxlx"
    receipt = rebuild(once(args.base_folder), output)
    (args.output_folder / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
