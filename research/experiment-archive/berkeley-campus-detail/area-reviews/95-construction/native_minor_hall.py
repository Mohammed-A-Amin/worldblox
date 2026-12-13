"""Bake Minor Hall's entrance and three nearby sash bays into a packed campus."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns, virtual_blobs
from worldblox.studio_preview import pack_node

FEATURE = "w24024672"
TILE = "r03_c07"
HOST = f"{TILE}_{FEATURE}_0_0_0_building"
WALL = HOST + "-wall-finish"
WALL_HASH = "769cc831a24a89c76582a0f2d26e92afa913c9a064ace323785d89d7273774e2"
STATIONS = {
    11: (306.1256162275123, 50.33247090706635, 40.93591809212046),
    12: (306.41907275728806, 50.33247090706635, 44.56477065813874),
    13: (306.71252928706406, 50.33247090706635, 48.19362322415691),
    14: (306.9457697052902, 49.30363006591797, 51.077849691451036),
}
TARGETS = {f"facade-{FEATURE}-0-1-{i}-0": i for i in STATIONS}
AXIS = (0.0806044516970121, 0.9967461674702461)
SCALE = 0.28
STONE = (199, 195, 179, 255)
REVEAL = (169, 165, 151, 255)
FRAME = (104, 111, 99, 255)
DOOR = (144, 147, 139, 255)
GLASS = (60, 69, 67, 255)
SOURCES = ("photo-reference/d7d7a59d936dd186.jpg",
           "accessibility-photos/cdc5cc0f7290d8a0b4.jpg",
           "accessibility-photos/4d5b07dd763949177d.jpg")
SURVEY = "build/wall-observability/edges.json#w24024672-e0001"


def value(item):
    return item.find('Properties/string[@name="Value"]')


def package(tree):
    storage = children_by_name(tree.getroot())["ReplicatedStorage"]
    return children_by_name(children_by_name(storage)["WorldbloxPreview"])


def blob_at(geometry, info):
    holder = ET.Element("Geometry")
    holder.append(geometry[info["key"]])
    return virtual_blobs(holder)[info["key"]]


def make_insert(row, entrance):
    """Author in the installed aperture's local metric frame, positive Z inward."""
    pieces = []

    def block(left, right, low, high, front, back, color):
        lo, hi = np.array([left, low, front]), np.array([right, high, back])
        solid = trimesh.creation.box(extents=hi - lo)
        solid.apply_translation((lo + hi) / 2)
        solid.visual.vertex_colors = np.tile(color, (len(solid.vertices), 1))
        pieces.append(solid)

    if entrance:
        half = .91 * row["widthScale"]
        low, high = -1.07, 1.01
        # The sill is registered to the existing approach way and stock aperture.
        block(-half - .06, half + .06, low - .27, low + .015, -.19, .39, STONE)
        for left, right in ((-half - .30, -half), (half, half + .30)):
            block(left, right, low - .055, high, -.105, .39, REVEAL)
            for course in range(6):
                bottom = low + course * (high - low) / 6
                block(left, right, bottom + .010, bottom + (high - low) / 6 - .008,
                      -.20, -.079, STONE)
        block(-half - .31, half + .31, high, high + .19, -.22, .38, STONE)
        block(-half, half, low, high, .345, .40, DOOR)
        for sign in (-1, 1):
            x0, x1 = sorted((sign * .047, sign * (half - .075)))
            block(x0, x1, low + .73, high - .27, .298, .35, GLASS)
            mid = (x0 + x1) / 2
            block(mid - .019, mid + .019, low + .73, high - .27, .275, .313, DOOR)
            for y in (low + 1.10, low + 1.47):
                block(x0, x1, y - .018, y + .018, .275, .313, DOOR)
            handle = sign * .098
            block(handle - .013, handle + .013, low + .65, low + .79, .245, .302, FRAME)
        block(-half + .065, half - .065, high - .218, high - .052, .294, .35, GLASS)
    else:
        half = (.54 + .77 / 2) * row["widthScale"]
        low, high = -.86 * row["heightScale"], .89 * row["heightScale"]
        # Bridge the twin stock apertures with one masonry-framed sash.
        block(-half - .026, half + .026, low - .022, high + .022, -.040, .021, GLASS)
        for left, right in ((-half - .075, -half + .035), (half - .035, half + .075)):
            block(left, right, low, high, -.17, .025, STONE)
        block(-half - .095, half + .095, low - .07, low + .022, -.20, .025, STONE)
        block(-half - .065, half + .065, high - .025, high + .076, -.15, .025, STONE)
        for x in (-half / 2, 0., half / 2):
            block(x - .019, x + .019, low, high, -.073, -.038, FRAME)
        for y in (low + .23, (low + high) / 2):
            block(-half, half, y - .018, y + .018, -.075, -.038, FRAME)

    if not all(piece.is_volume for piece in pieces):
        raise ValueError("Minor Hall insert contains an open or inverted solid")
    mesh = trimesh.util.concatenate(pieces)
    east, south = AXIS
    transform = np.array([[east, 0, -south, row["xyz"][0]],
                          [0, 1, 0, row["xyz"][1]],
                          [south, 0, east, row["xyz"][2]],
                          [0, 0, 0, 1]])
    return mesh.apply_transform(transform)


def apply_minor_hall(tree):
    """Patch a parsed native place and return metadata and intended additions."""
    nodes = package(tree)
    manifest = value(nodes["manifest"])
    meta = json.loads(manifest.text)
    geometry = children_by_name(nodes["Geometry"])
    host, = (part for part in meta["meshes"] if part["node"] == WALL)
    if meta["metersPerStud"] != SCALE or sha256(blob_at(geometry, host)).hexdigest() != WALL_HASH:
        raise ValueError("Minor Hall wall mesh or native scale changed")
    recipe = value(nodes["LocalFacadePlacements"])
    layout = json.loads(recipe.text)
    batches = [value(item) for item in children_by_name(nodes["FacadeBatches"]).values()]
    groups = [(recipe, layout["modules"]), *[(node, json.loads(node.text)) for node in batches]]
    targets = [row for _, rows in groups for row in rows if row["id"] in TARGETS]
    if len(targets) != len(TARGETS) or {row["id"] for row in targets} != TARGETS.keys():
        raise ValueError("Minor Hall target modules are missing or duplicated")

    additions = {}
    for row in targets:
        station = TARGETS[row["id"]]
        entrance = station == 14
        expected = ("Inset-Entry", 1.2830839646376633, 1.0) if entrance else ("Inset-StoneTwin", 1.236, .85)
        if (tuple(row["xyz"]) != STATIONS[station] or tuple(row["along"]) != AXIS
                or row["wall"] != FEATURE + "-0-1"
                or (row["kit"], row["widthScale"], row["heightScale"]) != expected
                or (entrance and row.get("approachWay") != "w1377942712")):
            raise ValueError(f"Minor Hall aperture moved or changed: {row['id']}")
        name = f"{HOST}-photo-{'entrance' if entrance else f'sash-{station}'}"
        if any(part["node"] == name for part in meta["meshes"]):
            raise ValueError(f"Duplicate patch node: {name}")
        mesh = make_insert(row, entrance)
        extents = pack_node(np.eye(4), mesh, {"vertex_colors": mesh.visual.vertex_colors},
                            np.zeros(3), SCALE, nodes["Geometry"], nodes["Images"], meta, name, None)
        if (len(extents) != 1 or np.any(extents[0][0] < meta["bounds"][0])
                or np.any(extents[0][1] > meta["bounds"][1])):
            raise ValueError(f"Minor Hall insert exceeded native bounds: {name}")
        part = meta["meshes"][-1]
        part["walkable"] = False
        meta["triangles"] += part["faces"]
        additions[name] = mesh
    for node, rows in groups:
        retained = [row for row in rows if row["id"] not in TARGETS]
        if len(retained) == len(rows):
            continue
        if node is recipe:
            layout["modules"] = retained
        node.text = json.dumps(layout if node is recipe else retained, separators=(",", ":"))
    manifest.text = json.dumps(meta, separators=(",", ":"))
    return meta, additions


def replay_minor_hall(source, destination):
    """Write a separate native place and verify every authored triangle after readback."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError(destination)
    tree = ET.parse(source)
    original = package(tree)
    meta_before = json.loads(value(original["manifest"]).text)
    mesh_count = len(meta_before["meshes"])
    geometry_before = children_by_name(original["Geometry"])
    collision, = (part for part in meta_before["meshes"] if part["node"] == "Collision-" + HOST)
    collision_hash = sha256(blob_at(geometry_before, collision)).hexdigest()
    _, additions = apply_minor_hall(tree)
    try:
        with destination.open("xb") as output:
            tree.write(output, encoding="utf-8", xml_declaration=True)
        after = package(ET.parse(destination))
        meta = json.loads(value(after["manifest"]).text)
        geometry = children_by_name(after["Geometry"])
        if meta["meshes"][:mesh_count] != meta_before["meshes"]:
            raise ValueError("An original native mesh manifest row changed")
        if sha256(blob_at(geometry, collision)).hexdigest() != collision_hash:
            raise ValueError("Minor Hall original collision changed")
        errors = {}
        for part in meta["meshes"][mesh_count:]:
            positions = (geometry_columns(part, blob_at(geometry, part))[0] + part["center"]) * SCALE
            mesh = additions[part["node"]]
            error = float(np.max(abs(positions - mesh.triangles)))
            if error > .00003 or part["walkable"]:
                raise ValueError(f"Native Minor Hall triangle readback drift: {error}")
            errors[part["node"]] = error
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return {
        "feature": FEATURE, "tile": TILE, "wall": FEATURE + "-0-1",
        "survey_edge": SURVEY, "approach_way": "w1377942712",
        "source_photos": list(SOURCES), "meters_per_stud": SCALE,
        "retired_placement_ids": sorted(TARGETS),
        "assembly_centers_m": STATIONS,
        "dimensions_m": {"entrance_stock_mouth": [1.82 * 1.2830839646376633, 2.08],
                         "entrance_sill_NAVD88": 57 + STATIONS[14][1] - 1.07,
                         "door_back_inward_from_module": .40, "jamb_relief": .20,
                         "sill_foundation_below_threshold": .27,
                         "sash_stock_outer_mouth": [1.85 * 1.236, 1.75 * .85],
                         "adjacent_sash_pitch": 3.64069882655235},
        "dimensions_basis": "Native apertures and approach anchor. Relief and pane layout are photo-informed estimates.",
        "native_triangles": {part["node"]: part["faces"] for part in meta["meshes"][mesh_count:]},
        "native_readback_max_error_m": errors,
        "original_collider_sha256": collision_hash,
        "scope": "East entrance and three adjacent ground-floor window bays. Exterior visual meshes.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    result = replay_minor_hall(args.source, args.destination)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
