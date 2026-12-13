"""Replay the photo-fitted Genetics and Plant Biology south elevation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from shapely import box, constrained_delaunay_triangles
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_davis_west import payload, read_payload, all_placements, read_mesh_blob, state_digest
from worldblox.studio_preview import pack_node

FEATURE = "w24024685"
EDGE = "w24024685-e0001"
WALL = "w24024685-0-1"
HOST = "r01_c01_w24024685_0_0_0_building"
NODE = HOST + "-south-photo-elevation"
ORIGIN = np.array([783.0683062573597, 57.0, 405.1282866519269])
ANCHOR = np.array([223.13927320102465, 230.12396622330448]) - ORIGIN[[0, 2]]
AXIS = np.array([-0.9975619125597922, 0.06978703755031875])
OUT = np.array([AXIS[1], -AXIS[0]])
LENGTH = 48.98641488111271
EAVE = 28.66
# Native top-of-terrace rays at the center of the dark courtyard entrance.
THRESHOLD = 18.60
FACE = .115
BACK = .025
WINDOWS = [
    (115, 136, 247, 281, "shutter"),
    (150, 170, 244, 279, "open"),
    (186, 207, 243, 278, "shutter"),
    (224, 247, 241, 277, "open"),
    (263, 287, 240, 275, "shutter"),
    (305, 330, 239, 274, "open"),
    (347, 374, 237, 273, "open"),
    (393, 421, 234, 271, "open"),
    (441, 470, 231, 270, "open"),
    (491, 522, 229, 268, "open"),
    (546, 579, 226, 266, "shutter"),
    (602, 638, 223, 264, "shutter"),
]
RETIRED = {
    f"facade-{WALL}-{bay}-{row}"
    for bay in range(10) for row in range(2) if (bay, row) != (4, 0)
}
HOST_HASHES = {
    HOST: "0598aab3aa3032b8c1f036613fba75857162e970a23e74ba46085376076e040b",
    HOST + "-wall-finish": "64da25ee0d3afcc1bd596feeb5b72bc36ae4b4bec7fba3e1a459339f83c1780f",
    "Collision-" + HOST: "745c5ee1d709361be899aa84d0c1930873460cc5cfe6015a70db7f2e65c1a6a2",
}
SOURCES = [
    {
        "file": "GPB-Building.jpg",
        "website": "https://dac.berkeley.edu/wayfinding/campus-buildings/genetics-plant-biology",
        "sha256": "8a13f23567d5a88d9cb090dd89f226358b61081eca6a926f3109b2ccde3eadff",
    },
    {
        "file": "photo-reference/dc1ddfbd4c629665.jpg",
        "website": "https://www.berkeley.edu/wp-content/uploads/2024/04/genetics.jpg",
        "sha256": "08bbe4f19e8d8ea5c0ceb8610f2049e83a1331492e1c3bc12ef8457e7caffaa1",
    },
]


def world(points, depth):
    ground = ANCHOR + points[:, :1] * AXIS + depth * OUT
    return np.column_stack((ground[:, 0], points[:, 1], ground[:, 1]))


def station(x):
    # One-dimensional perspective fit using the visible spacing progression.
    # The eastern abutment is partly hidden by trees.
    vanishing, west, east = -1450, 42, 797
    fraction = (x - west) / (x - vanishing) * (east - vanishing) / (east - west)
    return LENGTH * (1 - fraction)


def height(x, y):
    eave_y = 242 - .053 * (x - 42)
    grade_y = 354 + .004 * (x - 42)
    return THRESHOLD + (EAVE - THRESHOLD) * (grade_y - y) / (grade_y - eave_y)


def panel(polygon, depth, color):
    triangles = []
    for tri in constrained_delaunay_triangles(polygon).geoms:
        pts = np.array(tri.exterior.coords)[:3]
        if tri.exterior.is_ccw:
            pts = pts[::-1]
        triangles.append(world(pts, depth))
    verts = np.concatenate(triangles)
    mesh = trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1, 3), process=False)
    mesh.visual.vertex_colors = [*color, 255]
    return mesh


def block(stations, levels, depths, color):
    lo = np.array([stations[0], levels[0], depths[0]])
    hi = np.array([stations[1], levels[1], depths[1]])
    mesh = trimesh.creation.box(extents=hi - lo)
    local = mesh.vertices + (lo + hi) / 2
    mesh.vertices = world(local[:, :2], local[:, 2:])
    # Local station/up/out is left handed relative to the assembled world.
    mesh.invert()
    mesh.visual.vertex_colors = [*color, 255]
    return mesh


def build_mesh():
    ivory = (217, 209, 180)
    trim = (183, 177, 151)
    teal = (62, 96, 95)
    glass = (35, 54, 53)
    elements = []
    apertures = []
    measurements = []
    for x0, x1, y0, y1, kind in WINDOWS:
        center = (x0 + x1) / 2
        s0, s1 = station(x1), station(x0)
        sill, head = height(center, y1), height(center, y0)
        measurements.append([s0, s1, sill, head, kind])
        opening = box(s0, sill, s1, head)
        apertures.append(opening)
        elements.append(panel(opening, BACK, teal if kind == "shutter" else glass))
        elements.append(block((s0 - .045, s1 + .045), (sill - .085, sill),
                              (BACK, FACE + .055), trim))
        for s in (s0, s1):
            elements.append(block((s - .028, s + .028), (sill, head), (BACK, FACE), teal))
        for fraction in ((.5,) if kind == "shutter" else (.23, .50, .77)):
            s = s0 + (s1 - s0) * fraction
            elements.append(block((s - .022, s + .022), (sill, head), (BACK, BACK + .027),
                                  (33, 64, 65) if kind == "shutter" else teal))
        if kind == "open":
            mid = sill + .42 * (head - sill)
            elements.append(block((s0, s1), (mid - .019, mid + .019), (BACK, BACK + .025), teal))
    portal_s0, portal_s1 = station(471), station(225)
    portal_head = height(346, 299)
    portal = box(portal_s0, THRESHOLD, portal_s1, portal_head)
    apertures.append(portal)
    elements.append(panel(portal, BACK, (30, 34, 30)))
    for x0, x1 in ((226, 293), (389, 470)):
        s0, s1 = station(x1), station(x0)
        sill, head = THRESHOLD + .13, portal_head - .14
        elements.append(panel(box(s0, sill, s1, head), BACK + .003,
                              (52, 68, 61) if x0 < 300 else (94, 110, 96)))
        for s in np.linspace(s0, s1, 8):
            elements.append(block((s - .02, s + .02), (sill, head), (BACK, BACK + .035), teal))
        for level in (sill, sill + (head - sill) * .60, head):
            elements.append(block((s0, s1), (level - .022, level + .022), (BACK, BACK + .035), teal))
    for x in (297, 385):
        s = station(x)
        elements.append(block((s - .24, s + .24), (THRESHOLD - .035, portal_head + .015),
                              (BACK, FACE + .16), ivory))
    # Overlap the support plane. Only the photo-confirmed elevation receives new finish.
    bottom = 17.35
    backdrop = box(.075, bottom, LENGTH - .075, EAVE)
    for s in (.075, LENGTH - .075):
        elements.append(block((s - .018, s + .018), (bottom, EAVE),
                              (-.04, FACE), ivory))
    elements.append(block((.075, LENGTH - .075), (EAVE - .025, EAVE),
                          (-.04, FACE), ivory))
    elements.append(block((portal_s0, portal_s1), (portal_head - .035, portal_head),
                          (BACK, FACE), trim))
    for opening in apertures:
        backdrop = backdrop.difference(opening)
    elements.append(panel(backdrop, FACE, ivory))
    return trimesh.util.concatenate(elements), measurements, list(portal.bounds)


def guard_host(meta, arrays):
    refs = children_by_name(arrays)
    for node, digest in HOST_HASHES.items():
        info, = (row for row in meta["meshes"] if row["node"] == node)
        data = read_mesh_blob(refs[info["key"]], info["key"])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Genetics south support geometry changed at {node}")


def replay_genetics_south(source, destination):
    """Write a new place and conversion sidecar in a fresh proof or integration directory."""
    source, destination = map(Path, (source, destination))
    conversion = destination.with_name("conversion.json")
    if source.resolve() == destination.resolve() or destination.exists() or conversion.exists():
        raise FileExistsError("Choose a fresh output directory for the Genetics place and sidecar")
    tree = ET.parse(source)
    nodes = payload(tree.getroot())
    manifest, meta, recipe_value, recipe, batches = read_payload(nodes)
    if meta["metersPerStud"] != .28 or any(row["node"] == NODE for row in meta["meshes"]):
        raise ValueError("Expected standard native scale and an unpatched Genetics elevation")
    guard_host(meta, nodes["Geometry"])
    placements = all_placements(recipe, batches)
    retired = [row for row in placements if row["id"] in RETIRED]
    if len(retired) != len(RETIRED) or any(row["wall"] != WALL or row["kit"] != "Inset-Sash" for row in retired):
        raise ValueError("Genetics south stock sash placements changed")
    retained = state_digest([row for row in placements if row["id"] not in RETIRED])
    original_meshes = meta["meshes"].copy()
    recipe["modules"] = [row for row in recipe["modules"] if row["id"] not in RETIRED]
    recipe_value.text = json.dumps(recipe, separators=(",", ":"))
    for value, rows in batches:
        if any(row["id"] in RETIRED for row in rows):
            value.text = json.dumps([row for row in rows if row["id"] not in RETIRED], separators=(",", ":"))
    mesh, windows, portal = build_mesh()
    if np.min(mesh.area_faces) <= 1e-10:
        raise ValueError("Degenerate Genetics facade triangle")
    extents = pack_node(np.eye(4), mesh, {"vertex_colors": mesh.visual.vertex_colors},
                        np.zeros(3), .28, nodes["Geometry"], nodes["Images"], meta, NODE, None)
    if len(extents) != 1 or np.any(extents[0][0] < meta["bounds"][0]) or np.any(extents[0][1] > meta["bounds"][1]):
        raise ValueError("Genetics mesh did not remain inside the original regional bounds")
    meta["meshes"][-1]["walkable"] = False
    meta["triangles"] += len(mesh.faces)
    manifest.text = json.dumps(meta, separators=(",", ":"), allow_nan=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        tree.write(staged, encoding="utf-8", xml_declaration=True)
        del tree, nodes
        proof = payload(ET.parse(staged).getroot())
        _, baked, _, baked_recipe, baked_batches = read_payload(proof)
        guard_host(baked, proof["Geometry"])
        if (baked["meshes"][:-1] != original_meshes
                or state_digest(all_placements(baked_recipe, baked_batches)) != retained):
            raise ValueError("Retained native meshes or facade placements changed")
        info = baked["meshes"][-1]
        blob = read_mesh_blob(children_by_name(proof["Geometry"])[info["key"]], info["key"])
        xyz = (geometry_columns(info, blob)[0] + info["center"]) * .28
        error = float(np.max(abs(xyz - mesh.triangles)))
        if error > .00003 or info["walkable"]:
            raise ValueError("Genetics native mesh failed serialized geometry verification")
        staged_sidecar = Path(temp) / conversion.name
        staged_sidecar.write_text(json.dumps({"place": destination.name, **baked}, indent=2) + "\n")
        os.link(staged_sidecar, conversion)
        try:
            os.link(staged, destination)
        except OSError:
            conversion.unlink()
            raise
    return {
        "status": "native_local_copy_verified",
        "feature": FEATURE,
        "survey_edge": EDGE,
        "stock_wall": WALL,
        "mesh_node": NODE,
        "triangle_count": len(mesh.faces),
        "source_photos": SOURCES,
        "suppressed_procedural_children": sorted(RETIRED),
        "entry_station_y_bounds_m": portal,
        "window_measurements_station_start_end_sill_head_m": windows,
        "add_to_local_y_for_navd88_m": float(ORIGIN[1]),
        "ground_attachment": {
            "terrace_center_top_local_y_m": THRESHOLD,
            "concrete_surface": "r01_c01_concrete_3",
            "measured_top_at_stations_15_20_25_m": [18.60668, 18.63736, 18.64981],
            "probe_outward_distance_m": .5,
            "veneer_embedded_to_local_y_m": 17.35,
        },
        "maximum_readback_error_m": error,
        "collision": "Original building collider and terrace unchanged. Portal is visual relief.",
        "measurement_basis": "Photo perspective fit to surveyed south footprint and packed elevation; right corner partially occluded; opening depth modeled as shallow relief.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    result = replay_genetics_south(args.source, args.destination)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
