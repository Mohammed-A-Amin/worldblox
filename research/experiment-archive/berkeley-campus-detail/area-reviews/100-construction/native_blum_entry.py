"""Pack Blum Hall's photo-derived south doorway into its existing native recess."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_davis_west import all_placements, payload, read_mesh_blob, read_payload
from worldblox.experiment import mesh_heights
from worldblox.studio_preview import pack_node

FEATURE = "w24025049"
TILE = "r00_c05"
TARGET = "facade-w24025049-0-0-4-0"
HOST = f"{TILE}_{FEATURE}_0_0_0_building-wall-finish"
NODE = f"{TILE}_{FEATURE}_south_framed_entry"
SCALE = .28
ORIGIN = np.array([783.0683062573597, 57., 405.1282866519269])
ANCHOR = np.array([-63.41074793299413, 49.343013000488284, -356.88494507595124])
ALONG = np.array([-.9870406178872324, .16047061612890473])
OUTWARD = np.array([ALONG[1], -ALONG[0]])
PHOTOS = [
    "accessibility-photos/bf3df933fbe7f60efe.jpg",
    "accessibility-photos/23e42dffe02ee86ca2.jpg",
]


def to_scene(local):
    matrix = np.array([[ALONG[0], 0, OUTWARD[0]], [0, 1, 0],
                       [ALONG[1], 0, OUTWARD[1]]])
    return np.asarray(local) @ matrix.T + ANCHOR


def native_triangles(row, refs):
    raw = read_mesh_blob(refs[row["key"]], row["key"])
    return (geometry_columns(row, raw)[0].astype(float) + row["center"]) * SCALE


def make_entry(width, toe_grade):
    # Local station increases to the viewer's left. The operable leaf is on the right.
    half = width / 2
    bottom, top = -1.07, 1.09
    joint = -.025
    pieces = []
    silver = [140, 145, 143, 255]
    charcoal = [38, 43, 42, 255]
    glass = [43, 55, 54, 255]
    upper_glass = [65, 77, 73, 255]

    def block(x0, x1, y0, y1, z0, z1, color):
        midpoint = [(x0+x1)/2, (y0+y1)/2, (z0+z1)/2]
        solid = trimesh.creation.box(extents=[x1-x0, y1-y0, z1-z0])
        solid.apply_translation(midpoint)
        solid.visual.vertex_colors = np.tile(color, (len(solid.vertices), 1))
        pieces.append(solid)

    # The outer surround laps the existing masonry, while deep jambs cover the reveal.
    for x0, x1 in [(-half-.065, -half+.055), (half-.055, half+.065)]:
        block(x0, x1, bottom, top, -.11, .067, charcoal)
    block(-half-.065, half+.065, top-.055, top+.065, -.11, .067, charcoal)
    block(-half-.035, half+.035, bottom-.035, bottom+.025, -.14, .108, silver)
    block(joint-.042, joint+.042, bottom+.025, top-.055, -.107, .043, charcoal)

    # Silver leaf rails, dark sidelight mullions, and separate inset glazing volumes.
    left, right = -half+.055, joint-.042
    block(left, right, bottom+.025, bottom+.28, -.104, .025, silver)
    block(left, right, top-.16, top-.055, -.104, .025, silver)
    block(left, left+.063, bottom+.28, top-.16, -.104, .025, silver)
    block(right-.063, right, bottom+.28, top-.16, -.104, .025, silver)
    block(left+.063, right-.063, bottom+.28, top-.16, -.092, -.044, glass)
    handle = right-.105
    block(handle-.014, handle+.014, -.14, .15, .053, .082, silver)
    for low in (-.14, .12):
        block(handle-.014, handle+.014, low, low+.03, .023, .055, silver)

    left, right = joint+.042, half-.055
    courses = [(bottom+.025, bottom+.10), (-.23, -.188), (.53, .574)]
    for y0, y1 in courses:
        block(left, right, y0, y1, -.104, .036, charcoal)
    for y0, y1, color in [(courses[0][1], -.23, glass), (-.188, .53, glass),
                          (.574, top-.055, upper_glass)]:
        block(left, right, y0, y1, -.098, -.042, color)
    # The existing approach slopes across the sill. Close the gap with a masonry
    # plinth whose bottom follows the sampled native approach.
    apron = trimesh.creation.box(extents=[width+.07, .2, .15])
    vertices = apron.vertices.copy()
    for index, (x, y, z) in enumerate(vertices):
        grade = toe_grade[0] if x < 0 else toe_grade[1]
        vertices[index] = [x, -1.092 if y > 0 else min(grade-.025, -1.12),
                           z+.033]
    apron.vertices = vertices
    apron.visual.vertex_colors = np.tile([137, 135, 124, 255], (len(vertices), 1))
    pieces.append(apron)
    mesh = trimesh.util.concatenate(pieces)
    mesh.vertices = to_scene(mesh.vertices)
    # The station/outward basis has negative determinant.
    mesh.invert()
    if not all(part.is_volume for part in mesh.split(only_watertight=False)):
        raise ValueError("Blum entry contains a component that is not a closed oriented solid")
    return mesh


def inspect_host(meta, refs, width):
    rows = {r["node"]:r for r in meta["meshes"]}
    wall = rows[HOST]
    triangles = native_triangles(wall, refs)
    shape = trimesh.Trimesh(triangles.reshape(-1, 3),
                           np.arange(triangles.size//3).reshape(-1, 3), process=False)
    stations = np.linspace(-width/2+.1, width/2-.1, 9)
    probes = [[x, 1.125, 1.] for x in stations]
    probes += [[side*(width/2+.032), y, 1.]
               for side in (-1, 1) for y in np.linspace(-.88, .94, 9)]
    directions = np.tile([-OUTWARD[0], 0, -OUTWARD[1]], (len(probes), 1))
    hits, indices, _ = shape.ray.intersects_location(to_scene(probes), directions, multiple_hits=False)
    depth = (hits[:, [0, 2]] - ANCHOR[[0, 2]]) @ OUTWARD
    if len(indices) != len(probes) or not np.all((depth > -.07) & (depth < .055)):
        raise ValueError(f"Blum frame no longer seats against its packed masonry: {len(indices)}, {depth}")
    nearby = []
    for row in meta["meshes"]:
        if not row.get("walkable") or not row["node"].startswith(TILE+"_"):
            continue
        tri = native_triangles(row, refs)
        off = tri[:, :, [0, 2]] - ANCHOR[[0, 2]]
        keep = (off.min(axis=1) <= 2).all(axis=1) & (off.max(axis=1) >= -2).all(axis=1)
        nearby.extend(tri[keep])
    floor = np.asarray(nearby).reshape(-1, 3)
    floor = trimesh.Trimesh(floor, np.arange(len(floor)).reshape(-1, 3), process=False)
    toe_stations = np.linspace(-width/2-.035, width/2+.035, 11)
    toe = to_scene([[x, 0., .108] for x in toe_stations])[:, [0, 2]]
    grade = mesh_heights(floor, toe)
    gap = ANCHOR[1]-1.045-grade
    if not np.isfinite(gap).all() or max(abs(gap)) > .32:
        raise ValueError(f"Blum threshold differs from the existing approach: {gap}")
    relative_grade = grade - ANCHOR[1]
    toe_grade = relative_grade[[0, -1]]
    if np.max(np.abs(relative_grade - np.linspace(*toe_grade, len(grade)))) > .022:
        raise ValueError("Blum entry plinth no longer follows its native approach")
    return toe_grade, {
        "wall_support_rays": len(depth),
        "wall_plane_outward_m": [float(depth.min()), float(depth.max())],
        "threshold_minus_existing_approach_m": [float(gap.min()), float(gap.max())],
        "plinth_sampled_ground_elevation_m": (grade + ORIGIN[1]).tolist(),
        "wall_blob_sha256": sha256(read_mesh_blob(refs[wall["key"]], wall["key"])).hexdigest(),
    }


def replay_blum_entry(source, destination):
    """Write a verified patched copy of a compatible native campus place."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError("Provide a new candidate path")
    tree = ET.parse(source)
    package = payload(tree.getroot())
    value, meta, recipe_node, recipe, batches = read_payload(package)
    rows = meta["meshes"][:]
    placements = all_placements(recipe, batches)
    matches = [p for p in placements if p["id"] == TARGET]
    if len(matches) != 1 or meta["metersPerStud"] != SCALE or any(r["node"] == NODE for r in rows):
        raise ValueError("Expected the original Blum entry once at native scale")
    entry = matches[0]
    if (entry["kit"] != "Inset-GlassEntry" or entry["wall"] != f"{FEATURE}-0-0"
            or not np.allclose(entry["xyz"], ANCHOR, rtol=0, atol=1e-8)
            or not np.allclose(entry["along"], ALONG, rtol=0, atol=1e-8)
            or entry["heightScale"] != 1):
        raise ValueError("Blum doorway anchor or recess changed")
    refs = children_by_name(package["Geometry"])
    width = 1.82 * entry["widthScale"]
    toe_grade, checks = inspect_host(meta, refs, width)
    mesh = make_entry(width, toe_grade)
    extents = pack_node(np.eye(4), mesh, {"vertex_colors": mesh.visual.vertex_colors},
                        np.zeros(3), SCALE, package["Geometry"], package["Images"], meta, NODE, None)
    if (len(meta["meshes"]) != len(rows)+1 or len(extents) != 1
            or np.any(extents[0][0] < meta["bounds"][0])
            or np.any(extents[0][1] > meta["bounds"][1])):
        raise ValueError("Blum entry exceeded the existing native campus extent")
    added = meta["meshes"][-1]
    added["walkable"] = False
    meta["triangles"] += len(mesh.faces)
    meta["sources"].append({"variant": "Blum Hall photo-derived south framed entry", "feature": FEATURE})
    value.text = json.dumps(meta, separators=(",", ":"))
    if entry in recipe["modules"]:
        recipe["modules"] = [p for p in recipe["modules"] if p["id"] != TARGET]
        recipe_node.text = json.dumps(recipe, separators=(",", ":"))
    for bucket, group in batches:
        if entry in group:
            bucket.text = json.dumps([p for p in group if p["id"] != TARGET], separators=(",", ":"))

    with NamedTemporaryFile(prefix=".blum-", suffix=".rbxlx", dir=destination.parent, delete=False) as f:
        pending = Path(f.name)
    try:
        tree.write(pending, encoding="utf-8", xml_declaration=True)
        old_geometry_refs = refs
        del tree, package
        reopened = payload(ET.parse(pending).getroot())
        _, after, _, after_recipe, after_batches = read_payload(reopened)
        if (after["meshes"][:-1] != rows or after["bounds"] != meta["bounds"]
                or after["metersPerStud"] != SCALE
                or all_placements(after_recipe, after_batches) != [p for p in placements if p["id"] != TARGET]):
            raise ValueError("Unrelated mesh metadata or facade placement changed")
        refs = children_by_name(reopened["Geometry"])
        if any(
            any(a.findtext("Properties/string[@name='Value']") != b.findtext("Properties/string[@name='Value']")
                for a,b in zip(left.findall("Item"), refs[key].findall("Item"), strict=True))
            for key,left in old_geometry_refs.items()
        ):
            raise ValueError("An original native geometry payload changed")
        triangles = native_triangles(after["meshes"][-1], refs)
        error = float(abs(triangles - mesh.triangles).max())
        if error > .00002 or after["meshes"][-1].get("walkable"):
            raise ValueError("Packed entry moved or acquired collision")
        os.link(pending, destination)
    finally:
        pending.unlink(missing_ok=True)
    return {
        "status": "verified_native_candidate",
        "feature": FEATURE, "host_wall": HOST, "suppressed_placement": TARGET,
        "native_node": NODE, "native_mesh_key": added["key"], "triangles": len(mesh.faces),
        "meters_per_stud": SCALE, "anchor_east_up_south_m": (ANCHOR+ORIGIN).tolist(),
        "opening_width_m": width, "opening_height_m": 2.16,
        "outer_width_m": width+.13, "maximum_projection_from_placement_m": .108,
        "photo_derived_leaf_clear_width_m": width/2-.248,
        "packed_max_error_m": error, "checks": checks, "source_photos": PHOTOS,
        "source_page": "https://odac.berkeley.edu/wayfinding/campus-buildings/blum-hall",
        "limits": "Photo proportions fitted to the existing south opening. Close-up georegistration and exact frame dimensions are unverified. Exterior glazing is opaque; stairs and collision are unchanged.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    receipt = replay_blum_entry(args.source, args.destination)
    args.receipt.write_text(json.dumps(receipt, indent=2)+"\n")
