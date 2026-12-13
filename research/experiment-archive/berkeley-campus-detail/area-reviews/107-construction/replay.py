"""Pack the courtyard-facing Bakar entrance on the original exterior shell."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name as named, geometry_columns, virtual_blobs
from worldblox.studio_preview import pack_node

FEATURE = "w32224854"
HOST = f"r02_c08_{FEATURE}_0_0_0_building"
NODE = f"{HOST}-courtyard-entrance"
WALL = f"{FEATURE}-0-6"
SCALE = 0.28
ENDS = np.array([[370.98960824, 1.77590482], [379.46258328, 1.29863040]])
GROUND = 52.59
STOCK = {f"facade-{FEATURE}-0-6-{bay}-{level}" for bay in (0, 1) for level in (0, 1)}
STOCK.update(f"trim-{FEATURE}-0-6-base-0-{i}" for i in range(3))
STOCK.add(f"trim-{FEATURE}-0-6-floor-band")
PHOTO = "https://odac.berkeley.edu/wayfinding/campus-buildings/haas-school-business"
MAP = "https://haas.berkeley.edu/wp-content/uploads/BH_buildings_colored3_faculty.jpg"
CLOSEUP = "https://commons.wikimedia.org/wiki/File:Barbara_%26_Gerson_Bakar_Faculty_Building,_Haas.JPG"
VALUE = "Properties/string[@name='Value']"
STONE = (163, 151, 130, 255)
TRIM = (184, 171, 146, 255)
GREEN = (43, 68, 64, 255)
GLASS = (36, 55, 55, 255)
FRAME = (49, 72, 65, 255)


def frame():
    axis = ENDS[1] - ENDS[0]
    along = axis / np.linalg.norm(axis)
    return along, np.array([-along[1], along[0]])


def entrance_mesh():
    along, outward = frame()
    pieces = []

    def block(x0, x1, y0, y1, z0, z1, color):
        lo = np.array([x0, y0, z0])
        hi = np.array([x1, y1, z1])
        part = trimesh.creation.box(extents=hi - lo)
        part.vertices += (lo + hi) / 2
        vertices = part.vertices.copy()
        part.vertices[:, [0, 2]] = (ENDS[0] + vertices[:, :1] * along
                                     + vertices[:, 2:] * outward)
        part.vertices[:, 1] += GROUND
        part.visual.vertex_colors = np.tile(color, (len(part.vertices), 1))
        pieces.append(part)

    # A closed display of the two-story assembly. Glass faces sit behind the piers.
    block(.03, 8.45, -.12, 8.45, -.09, .035, STONE)
    block(.24, 8.24, -.09, .055, .035, .24, TRIM)
    block(.62, 7.87, .055, 5.68, .035, .073, GLASS)
    block(.62, 7.87, 5.99, 8.12, .035, .073, GLASS)
    for left, right in ((.13, .69), (2.15, 2.83), (5.64, 6.32), (7.80, 8.36)):
        block(left, right, -.10, 8.45, .035, .27, STONE)
    block(.62, 7.87, 5.56, 6.01, .073, .205, STONE)
    block(2.84, 5.63, 5.69, 5.88, .205, .24, TRIM)
    for left, right in ((.69, 2.15), (2.83, 5.64), (6.32, 7.80)):
        for bottom, top in ((.06, 5.56), (6.01, 8.12)):
            for x in (left, (left + right) / 2, right - .065):
                block(x, x + .065, bottom, top, .073, .125, GREEN)
        for z in (2.45, 3.73, 4.66, 7.08):
            block(left, right, z, z + .065, .073, .125, GREEN)
    # Thick perimeter and meeting rail distinguish the central double doors.
    for x in (2.87, 4.18, 5.51):
        block(x, x + .105, .055, 2.47, .125, .205, FRAME)
    for y in (.055, .98, 2.38):
        block(2.87, 5.615, y, y + .09, .125, .205, FRAME)
    for x in (2.41, 5.87):
        block(x, x + .11, 2.15, 3.19, .27, .35, TRIM)
    return trimesh.util.concatenate(pieces)


def payload(tree):
    return named(named(named(tree.getroot())["ReplicatedStorage"])["WorldbloxPreview"])


def blob(arrays, key):
    holder = ET.Element("Geometry")
    holder.append(named(arrays)[key])
    return virtual_blobs(holder)[key]


def layout_edits(nodes):
    main = nodes["LocalFacadePlacements"].find(VALUE)
    recipe = json.loads(main.text)
    sources = [(main, recipe["modules"], recipe)]
    if "FacadeBatches" in nodes:
        for batch in named(nodes["FacadeBatches"]).values():
            item = batch.find(VALUE)
            sources.append((item, json.loads(item.text), None))
    matched = []
    for item, rows, parent in sources:
        removed = [row for row in rows if row["id"] in STOCK]
        if removed:
            matched.extend(removed)
            retained = [row for row in rows if row["id"] not in STOCK]
            if parent is not None:
                parent["modules"] = retained
            item.text = json.dumps(retained if parent is None else parent, separators=(",", ":"))
    if len(matched) != len(STOCK) or {row["id"] for row in matched} != STOCK or any(
        row["wall"] != WALL or row["feature"] != FEATURE for row in matched
    ):
        raise ValueError("The packed Haas placements do not match the original courtyard wall section")
    return [row["id"] for row in matched]


def replay_bakar_entrance(place):
    """Patch an integration copy in place, updating its native conversion sidecar."""
    place = Path(place)
    tree = ET.parse(place)
    nodes = payload(tree)
    stored = nodes["manifest"].find(VALUE)
    meta = json.loads(stored.text)
    conversion = place.with_name("conversion.json")
    if json.loads(conversion.read_text()) != {"place": place.name, **meta}:
        raise ValueError("The native conversion sidecar disagrees with the place")
    if meta["metersPerStud"] != SCALE or any(row["node"] == NODE for row in meta["meshes"]):
        raise ValueError("The Haas place is already patched or uses a different scale")
    existing = {row["node"]: row for row in meta["meshes"]}
    collider = existing["Collision-" + HOST]
    shell = existing[HOST + "-wall-finish"]
    arrays = nodes["Geometry"]
    shell_blob = blob(arrays, shell["key"])
    triangles = (geometry_columns(shell, shell_blob)[0] + shell["center"]) * SCALE
    corners = triangles.reshape(-1, 3)
    # Confirm the exact photo-matched wall plane is in the native shell.
    if any(np.min(np.linalg.norm(corners[:, [0, 2]] - edge, axis=1)) > .025 for edge in ENDS):
        raise ValueError("The Haas courtyard wall shifted from the surveyed footprint")
    old_collision = sha256(blob(arrays, collider["key"])).hexdigest()
    retired = layout_edits(nodes)
    mesh = entrance_mesh()
    if not mesh.is_watertight or not np.isfinite(mesh.vertices).all():
        raise ValueError("The Haas entrance contains an open or invalid solid")
    extents = pack_node(np.eye(4), mesh, {"vertex_colors": mesh.visual.vertex_colors}, np.zeros(3),
                        SCALE, arrays, nodes["Images"], meta, NODE, None)
    low, high = np.asarray(meta["bounds"])
    if len(extents) != 1 or np.any(extents[0][0] < low) or np.any(extents[0][1] > high):
        raise ValueError("The Haas addition exceeds the campus bounds")
    addition = meta["meshes"][-1]
    addition["walkable"] = False
    meta["triangles"] += len(mesh.faces)
    stored.text = json.dumps(meta, separators=(",", ":"))
    pending = place.with_suffix(".pending.rbxlx")
    try:
        tree.write(pending, encoding="utf-8", xml_declaration=True)
        readback = payload(ET.parse(pending))
        read_meta = json.loads(readback["manifest"].findtext(VALUE))
        read_arrays = readback["Geometry"]
        decoded = geometry_columns(addition, blob(read_arrays, addition["key"]))[0]
        error = float(np.max(np.abs((decoded + addition["center"]) * SCALE - mesh.triangles)))
        if (error > .00003 or read_meta != meta or
                sha256(blob(read_arrays, collider["key"])).hexdigest() != old_collision or
                blob(read_arrays, shell["key"]) != shell_blob):
            raise ValueError("The packed Haas mesh or technical shell failed native readback")
        pending.replace(place)
        conversion.write_text(json.dumps({"place": place.name, **meta}, indent=2) + "\n")
    finally:
        pending.unlink(missing_ok=True)
    return {
        "status": "native_mesh_verified",
        "feature_id": FEATURE, "wall_id": WALL, "native_node": NODE,
        "retired_procedural_child_ids": sorted(retired),
        "wall_endpoints_assembled_east_south_m": ENDS.tolist(),
        "threshold_assembled_y_m": GROUND + .055,
        "ground_datum_assembled_y_m": GROUND,
        "door_group_width_m": 2.745, "door_group_height_m": 2.47,
        "assembly_width_m": 8.42, "assembly_height_above_ground_m": 8.45,
        "maximum_relief_m": .35, "faces": len(mesh.faces),
        "readback_max_vertex_error_m": error, "host_collision_sha256": old_collision,
        "sources": {"entrance_photo": PHOTO, "campus_drawing": MAP, "trim_closeup": CLOSEUP,
                    "plan": "cached OSM way 32224854 nodes 361369067 and 361369068",
                    "ground": "v11 cached terrain/r02_c08.npy near courtyard bay"},
        "limitations": ("Door and pier sizes are photo-ratio estimates scaled to the surveyed wall. "
                        "The opaque glazing is a closed exterior display. Other courtyard walls are outside this patch.")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("place", type=Path, help="local integration copy with conversion.json")
    parser.add_argument("receipt", type=Path)
    arguments = parser.parse_args()
    arguments.receipt.write_text(json.dumps(replay_bakar_entrance(arguments.place), indent=2) + "\n")
