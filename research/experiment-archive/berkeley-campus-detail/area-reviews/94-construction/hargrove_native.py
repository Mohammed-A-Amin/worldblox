"""Replay the Hargrove east entrance and adjacent glazing onto the packed native place."""
import argparse
import base64
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
from shapely import Polygon, box, constrained_delaunay_triangles

import sys
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "research/berkeley/accuracy-pilot"))
from benchmark_native import children_by_name, geometry_columns
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

FEATURE = "w24025047"
ENTRANCE = "n12646721259"
HOST = "r03_c06_w24025047_0_0_0_building"
WALL = HOST + "-wall-finish"
COLLISION = "Collision-" + HOST
CHECKSUMS = {
    WALL: "19f0522a52611f80baacca282a6ef6364d195608757f0aebedec45aa31ceb823",
    COLLISION: "32e056ef54a42aa4a0505c94374af486bc990e4412bffa2606b10b447e929483",
}
SCALE = 0.28
ORIGIN = [783.0683062573597, 57.0, 405.1282866519269]
CORNER = np.array([190.29439958, 157.0344])
ALONG = np.array([-0.24061256744406076, -0.970621240437266])
OUT = np.array([-ALONG[1], ALONG[0]])
FLOOR = 40.845
DOOR = (20.49, FLOOR, 22.83, 43.56)
LOW = (22.83, 41.46, 32.13, 43.56)
UPPER = (28.14, 44.77, 32.13, 47.00)
DEPTH = 1.05
GLASS_DEPTH = 0.14
SUPPRESS = {
    "trim-w24025047-0-2-base-0-3",
    *("facade-w24025047-0-2-" + suffix for suffix in ("0-1", "0-2", "1-1", "2-1")),
}
PHOTO_PAGE = "https://odac.berkeley.edu/wayfinding/campus-buildings/hargrove-music-library"


def value(item):
    return item.find('Properties/string[@name="Value"]')


def blob(item):
    return base64.b64decode("".join(value(part).text for _, part in sorted(children_by_name(item).items())), validate=True)


def frame(xyz):
    flat = xyz[..., [0, 2]] - CORNER
    return np.stack((flat @ ALONG, xyz[..., 1], flat @ OUT), axis=-1)


def world(local):
    u, y, d = np.asarray(local).T
    x, z = (CORNER + u[:, None] * ALONG + d[:, None] * OUT).T
    return np.column_stack((x, y, z))


def cut_wall(columns, center, holes):
    """Clip only the east wall, retaining original corner attributes by interpolation."""
    projected = frame((columns[0] + center) * SCALE)
    output = [[] for _ in columns]
    removed = 0.0
    for idx, local in enumerate(projected):
        pieces = None
        if np.max(np.abs(local[:, 2])) < 0.012:
            tri = Polygon(local[:, :2])
            if tri.area > 1e-9 and tri.intersection(holes).area > 1e-9:
                difference = tri.difference(holes)
                removed += tri.area - difference.area
                matrix = np.vstack((local[:, :2].T, np.ones(3)))
                pieces = []
                for face in constrained_delaunay_triangles(difference).geoms:
                    xy = np.asarray(face.exterior.coords[:3])
                    if face.exterior.is_ccw != tri.exterior.is_ccw:
                        xy = xy[::-1]
                    pieces.append(np.linalg.solve(matrix, np.vstack((xy.T, np.ones(3)))).T)
        for buffer, column in zip(output, columns):
            if pieces is None:
                buffer.append(column[idx])
            else:
                buffer.extend(weights @ column[idx] for weights in pieces)
    return [np.array(buffer) for buffer in output], removed


def openings():
    surfaces = defaultdict(list)

    def quad(group, a, b, c, d):
        surfaces[group].extend(((a, b, c), (a, c, d)))

    def panel(group, u0, y0, u1, y1, depth):
        quad(group, (u0, y0, depth), (u1, y0, depth), (u1, y1, depth), (u0, y1, depth))

    def reveals(group, rect, depth):
        a, low, b, high = rect
        quad(group, (a, low, depth), (a, high, depth), (a, high, .004), (a, low, .004))
        quad(group, (b, high, depth), (b, low, depth), (b, low, .004), (b, high, .004))
        quad(group, (a, high, depth), (b, high, depth), (b, high, .004), (a, high, .004))
        quad(group, (b, low, depth), (a, low, depth), (a, low, .004), (b, low, .004))

    reveals("vestibule", DOOR, -DEPTH)
    a, low, b, high = DOOR
    door_head = high - .34
    panel("glazing", a, low, b, high, -DEPTH)
    for u in (a+.045, (a+b)/2, b-.045):
        panel("frames", u-.034, low, u+.034, high, -DEPTH+.014)
    for y in (low+.065, door_head, high-.045):
        panel("frames", a, y-.034, b, y+.034, -DEPTH+.014)
    # The photo shows a deep dark opening, slim mullions and a concrete glazing base.
    for rect, panes in ((LOW, 7), (UPPER, 3)):
        reveals("frames", rect, -GLASS_DEPTH)
        a, low, b, high = rect
        for i, u in enumerate(np.linspace(a, b, panes+1)):
            left, right = max(a, u-.028), min(b, u+.028)
            panel("frames", left, low, right, high, -GLASS_DEPTH+.022)
            if i < panes:
                next_u = a + (b-a)*(i+1)/panes
                panel("glazing", right, low, next_u-.028, high, -GLASS_DEPTH)
        for y0, y1 in ((low, low+.045), (high-.045, high)):
            panel("frames", a, y0, b, y1, -GLASS_DEPTH+.025)
    a, sill, b, _ = LOW
    panel("concrete-plinth", a, 40.88, b, sill, .028)

    # Collision follows the recessed opening through to a sealed door plane.
    reveals("recess-collider", DOOR, -DEPTH)
    panel("recess-collider", *DOOR, -DEPTH)
    return {k: world(np.asarray(v).reshape(-1, 3)).reshape(-1, 3, 3) for k, v in surfaces.items()}


def add_mesh(geometry, metadata, category, xyz):
    colors = {
        "vestibule": (50, 49, 45, 255),
        "frames": (35, 25, 24, 255),
        "glazing": (33, 53, 61, 227),
        "concrete-plinth": (112, 100, 84, 255),
    }
    xyz = xyz / SCALE
    center = (xyz.min(axis=(0, 1)) + xyz.max(axis=(0, 1))) / 2
    normals = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    attrs = [
        (xyz-center, "<f4"),
        (np.repeat(normals[:, None], 3, axis=1), "<f4"),
        (np.zeros((*xyz.shape[:2], 2)), "<f4"),
        (np.broadcast_to(colors[category], (*xyz.shape[:2], 4)), "u1"),
    ]
    data, counts = pack_corners(attrs)
    info = dict(
        node=HOST+"-east-"+category, key="hargrove_east_"+category, center=center.tolist(),
        counts=counts, maps={}, faces=len(xyz), chunk=1, tile=None, doubleSided=True, walkable=False,
    )
    put_bytes(geometry, info["key"], data)
    metadata["meshes"].append(info)
    return info


def suppress_placements(payload):
    root_value = value(payload["LocalFacadePlacements"])
    recipe = json.loads(root_value.text)
    batches = [value(row) for row in children_by_name(payload["FacadeBatches"]).values()]
    removed = set()
    for item, data in [(root_value, recipe), *((item, json.loads(item.text)) for item in batches)]:
        rows = data["modules"] if isinstance(data, dict) else data
        kept = [row for row in rows if row["id"] not in SUPPRESS]
        if len(kept) == len(rows):
            continue
        removed.update(row["id"] for row in rows if row["id"] in SUPPRESS)
        if isinstance(data, dict):
            data["modules"] = kept
        else:
            data = kept
        item.text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    if removed != SUPPRESS:
        raise ValueError(f"Missing original placements: {SUPPRESS-removed}")


def publish(place, tree, metadata, conversion, original):
    with TemporaryDirectory(prefix=".hargrove-", dir=place.parent) as scratch:
        staged_place = Path(scratch) / place.name
        staged_conversion = Path(scratch) / conversion.name
        tree.write(staged_place, encoding="utf-8", xml_declaration=True)
        staged_conversion.write_text(json.dumps({"place": place.name, **metadata}, indent=2, allow_nan=False)+"\n")
        with staged_place.open("rb") as stream:
            digest = sha256()
            for chunk in iter(lambda: stream.read(1024*1024), b""):
                digest.update(chunk)
        staged_conversion.replace(conversion)
        try:
            staged_place.replace(place)
        except OSError:
            conversion.write_bytes(original)
            raise
    return digest.hexdigest()


def replay_hargrove_east(place, geometry_manifest):
    """Patch a caller-owned native RBXLX and its adjacent conversion.json."""
    place = Path(place)
    if geometry_manifest["meters_per_stud"] != SCALE or geometry_manifest["assembled_origin_east_up_south_m"] != ORIGIN:
        raise ValueError("Hargrove assembly frame changed")
    conversion = place.with_name("conversion.json")
    original = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())["ReplicatedStorage"]
    payload = children_by_name(children_by_name(storage)["WorldbloxPreview"])
    native_manifest = value(payload["manifest"])
    metadata = json.loads(native_manifest.text)
    if metadata["metersPerStud"] != SCALE or json.loads(original) != {"place": place.name, **metadata}:
        raise ValueError("Hargrove conversion and packed manifest disagree")
    geometry = payload["Geometry"]
    arrays = children_by_name(geometry)
    if any(key.startswith("hargrove_east_") for key in arrays):
        raise ValueError("Hargrove patch is already present")
    targets = {row["node"]: row for row in metadata["meshes"] if row["node"] in CHECKSUMS}
    if targets.keys() != CHECKSUMS.keys():
        raise ValueError("Hargrove host chunks missing")
    removed_areas = {}
    additions = openings()
    for node, row in targets.items():
        raw = blob(arrays[row["key"]])
        if sha256(raw).hexdigest() != CHECKSUMS[node]:
            raise ValueError(f"Original Hargrove mesh changed: {node}")
        if node == WALL:
            holes = box(*DOOR).union(box(*LOW)).union(box(*UPPER))
        else:
            holes = box(*DOOR)
        center = np.array(row["center"])
        columns, removed = cut_wall(geometry_columns(row, raw), center, holes)
        if node == COLLISION:
            # Keep the original collision chunk and append the five vestibule boundary surfaces.
            recess = additions.pop("recess-collider") / SCALE
            normal = np.cross(recess[:, 1]-recess[:, 0], recess[:, 2]-recess[:, 0])
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            for i, new in enumerate((recess-center, np.repeat(normal[:, None], 3, axis=1),
                                     np.zeros((*recess.shape[:2], 2)))):
                columns[i] = np.concatenate((columns[i], new))
            if len(columns) == 4:
                columns[3] = np.concatenate((columns[3], np.full((*recess.shape[:2], 4), 255)))
        if removed < 5 or len(columns[0]) >= 20_000:
            raise ValueError(f"Unexpected Hargrove aperture area: {node}, {removed}")
        data, row["counts"] = pack_corners([(arr, "<f4" if i < 3 else "u1") for i, arr in enumerate(columns)])
        row["faces"] = len(columns[0])
        geometry.remove(arrays[row["key"]])
        put_bytes(geometry, row["key"], data)
        removed_areas[node] = round(removed, 4)
    suppress_placements(payload)
    added = {group: add_mesh(geometry, metadata, group, xyz)["faces"] for group, xyz in additions.items()}
    metadata["triangles"] = sum(row["faces"] for row in metadata["meshes"])
    native_manifest.text = json.dumps(metadata, separators=(",", ":"), allow_nan=False)
    result_sha = publish(place, tree, metadata, conversion, original)
    return {
        "feature": FEATURE, "wall_feature": FEATURE+"-0-2", "tile": "r03_c06", "entrance_osm": ENTRANCE,
        "scale_m_per_stud": SCALE, "origin_east_up_south_m": ORIGIN, "place_sha256": result_sha,
        "entrance_center_east_up_south_assembled_m": world([[21.66, FLOOR, 0]])[0].tolist(),
        "measurements_m": {"entrance_width": 2.34, "entrance_height": 2.715, "entrance_recess": DEPTH,
                           "threshold_survey_datum": FLOOR+57, "lower_glazing_width_height": [9.30, 2.10],
                           "upper_glazing_width_height": [3.99, 2.23], "glazing_recess": GLASS_DEPTH},
        "terrains_and_survey": ["Rebuilt/geometry/terrain/r03_c06.npy", ".cache/osm/a34cccfeb0fa9cfd8466a8b1.json"],
        "photo_page": PHOTO_PAGE,
        "source_photos": ["accessibility-photos/4ca5e3daea3c3d0224.jpg", "accessibility-photos/313112a38a648994dd.jpg"],
        "added_mesh_triangles": added, "removed_wall_area_m2": removed_areas,
        "replaced_native_chunks": sorted(targets), "suppressed_stock_ids": sorted(SUPPRESS),
        "limitations": "Widths, glazing divisions and recess depth are photo estimates; the adjoining return and interior were outside scope. Native glazing alpha and local collision were checked in packed arrays only.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    source = next(args.base.glob("Roblox Studio/**/*.rbxlx"))
    destination = args.scratch / source.name
    shutil.copyfile(source, destination)
    shutil.copyfile(source.with_name("conversion.json"), destination.with_name("conversion.json"))
    manifest = json.loads((args.base/"Rebuilt/geometry/manifest.json").read_text())
    result = replay_hargrove_east(destination, manifest)
    (args.scratch/"receipt.json").write_text(json.dumps(result, indent=2)+"\n")
