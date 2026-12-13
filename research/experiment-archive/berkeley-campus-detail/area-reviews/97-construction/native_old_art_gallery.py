"""Replay the two photographed east bays into a packed Berkeley campus place."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import children_by_name, geometry_columns
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

FEATURE = "w24025029"
TILE = "r03_c05"
WALL = f"{FEATURE}-0-9"
HOST = f"{TILE}_{FEATURE}_0_0_0_building-wall-finish"
HOST_HASH = "5c416f84f8a7e3d4e5fb8923959928f0ab87093f75a8646b91a71cb8040555ff"
KEY = "old-art-gallery-east-bays"
SCALE = .28
ORIGIN = np.array([-38.95984763, 145.791])
ALONG = np.array([-.1599824335733621, -.9871198614899535])
OUT = np.array([-ALONG[1], ALONG[0]])
# From the southeast corner along the native east shell. Heights are relative to packed grade.
# Each tuple holds center, half clear width, fanlight spring height and fanlight rise.
BAYS = ((9.74, 1.60, 3.92, 2.13), (15.67, 1.53, 3.91, 2.10))
STOCK = {f"facade-{WALL}-{index}-0" for index in (2, 4)}
VALUE = 'Properties/string[@name="Value"]'


def native_blob(item):
    return base64.b64decode("".join(row.findtext(VALUE) for _, row in sorted(
        children_by_name(item).items())), validate=True)


def ground_height(point, terrain):
    heights = []
    for xyz in terrain:
        xz = xyz[:, :, [0, 2]]
        nearby = ((xz.min(axis=1) <= point) & (xz.max(axis=1) >= point)).all(axis=1)
        for triangle in xyz[nearby]:
            start, b, c = triangle
            basis = np.stack(((b-start)[[0, 2]], (c-start)[[0, 2]]), axis=1)
            if abs(np.linalg.det(basis)) < 1e-8:
                continue
            u, v = np.linalg.solve(basis, point-start[[0, 2]])
            if min(u, v, 1-u-v) >= -1e-7:
                heights.append(start[1] + u*(b-start)[1] + v*(c-start)[1])
    if not heights:
        raise ValueError("The east threshold lacks local terrain support")
    return max(heights)


def build_bays(terrain):
    positions, colors, receipts = [], [], []
    angles = np.linspace(0, np.pi, 33)
    brick_palette = [(121, 65, 51), (139, 76, 58), (128, 69, 54), (147, 84, 65)]
    metal = (58, 63, 54)
    glazed = (93, 105, 106)
    leaf = (75, 77, 65)

    for center, radius, spring, rise in BAYS:
        floor = ground_height(ORIGIN + center*ALONG + .04*OUT, terrain)

        def triangle(points, color):
            absolute = np.array(points)
            xz = ORIGIN + (absolute[:, 0, None]+center)*ALONG + absolute[:, 2, None]*OUT
            positions.append(np.column_stack((xz[:, 0], absolute[:, 1]+floor, xz[:, 1])))
            colors.append((*color, 255))

        def quad(a, b, c, d, color):
            triangle((a, b, c), color)
            triangle((a, c, d), color)

        def rect(left, low, right, high, depth, color):
            quad((left, low, depth), (right, low, depth),
                 (right, high, depth), (left, high, depth), color)

        def bar(a, b, width, depth, color):
            a, b = np.array(a), np.array(b)
            offset = np.array([a[1]-b[1], b[0]-a[0]])
            offset *= width/(2*np.linalg.norm(offset))
            quad((*tuple(a-offset), depth), (*tuple(b-offset), depth),
                 (*tuple(b+offset), depth), (*tuple(a+offset), depth), color)

        def ring(inner, outer, depth, color):
            for a, b, c, d in zip(inner[:-1], outer[:-1], outer[1:], inner[1:]):
                quad((*a, depth), (*b, depth), (*c, depth), (*d, depth), color)

        # The opaque closure bridges the two stock inset cutouts already present in the host.
        rect(-radius, -.12, radius, spring+.04, .024, leaf)
        inner = np.column_stack((radius*np.cos(angles), spring+rise*np.sin(angles)))
        outer = np.column_stack(((radius+.25)*np.cos(angles), spring+(rise+.25)*np.sin(angles)))
        for index, (a, b, c, d) in enumerate(zip(inner[:-1], outer[:-1], outer[1:], inner[1:])):
            quad((*a, .095), (*b, .095), (*c, .095), (*d, .095), brick_palette[index % 4])
            quad((*a, .018), (*a, .095), (*d, .095), (*d, .018), brick_palette[0])
            quad((*b, -.018), (*c, -.018), (*c, .095), (*b, .095), brick_palette[1])
            triangle(((0, spring, .026), (*a, .026), (*d, .026)), glazed)

        for left, right in ((-radius-.25, -radius), (radius, radius+.25)):
            rect(left, -.12, right, spring, .095, brick_palette[1])
            for step in np.arange(.09, spring, .14):
                rect(left, step, right, step+.008, .097, (157, 131, 109))
            for x in (left, right):
                quad((x, -.12, -.018), (x, -.12, .095),
                     (x, spring, .095), (x, spring, -.018), brick_palette[0])

        inner_frame = np.column_stack(((radius-.075)*np.cos(angles),
                                       spring+(rise-.09)*np.sin(angles)))
        ring(inner_frame, inner, .063, metal)
        small = np.column_stack((.42*radius*np.cos(angles), spring+.42*rise*np.sin(angles)))
        small_inner = np.column_stack(((.42*radius-.06)*np.cos(angles),
                                       spring+(.42*rise-.06)*np.sin(angles)))
        ring(small_inner, small, .067, metal)
        for index in (8, 16, 24):
            bar(small[index], inner[index], .065, .067, metal)
        rect(-radius, spring-.12, radius, spring+.04, .072, metal)
        for x in (-radius+.045, -.49, .49, radius-.045):
            rect(x-.035, -.06, x+.035, spring, .069, metal)
        for left, right in ((-radius+.15, -.61), (-.37, .37), (.61, radius-.15)):
            rect(left, 1.69, right, spring-.23, .043, (156, 158, 147))
        for left, right in ((-radius+.15, -.61), (.61, radius-.15)):
            rect(left, 1.08, right, 1.57, .045, (123, 127, 118))
        rect(-radius, .12, radius, .19, .051, metal)

        # Sample all four corners so the sill spans the existing grade without altering terrain.
        sill = []
        for x, depth in ((-radius, .012), (radius, .012), (radius, .29), (-radius, .29)):
            height = ground_height(ORIGIN + (center+x)*ALONG + depth*OUT, terrain)
            sill.append((x, height-floor+.025, depth))
        quad(*reversed(sill), (174, 165, 145))
        for a, b in zip(sill, sill[1:]+sill[:1]):
            quad(a, b, (b[0], b[1]-.055, b[2]), (a[0], a[1]-.055, a[2]), (135, 128, 113))
        receipts.append(dict(center_from_southeast_m=center, clear_width_m=2*radius,
                             spring_height_m=spring, fanlight_rise_m=rise, grade_above_assembly_m=floor,
                             threshold_grade_contact_y_m=[round(p[1]+floor-.025, 4) for p in sill]))

    xyz = np.asarray(positions)
    normals = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    magnitude = np.linalg.norm(normals, axis=1)
    if not np.isfinite(xyz).all() or np.any(magnitude < 1e-8):
        raise ValueError("Invalid east facade triangle")
    normals /= magnitude[:, None]
    # Projection axes are measured along the east wall, whose outside face points east.
    xyz /= SCALE
    center = (xyz.max(axis=(0, 1))+xyz.min(axis=(0, 1)))/2
    blob, counts = pack_corners(((xyz-center, "<f4"),
                                 (np.repeat(normals[:, None], 3, axis=1), "<f4"),
                                 (np.zeros((len(xyz), 3, 2)), "<f4"),
                                 (np.repeat(np.array(colors)[:, None], 3, axis=1), "u1")))
    info = dict(key=KEY, node=f"{TILE}_{FEATURE}_east_brick_doors_fanlights", chunk=1,
                counts=counts, faces=len(xyz), center=center.tolist(), maps={}, tile=None,
                doubleSided=True, walkable=False)
    return info, blob, receipts


def trim_layout(payload):
    edits, removed, trimmed = [], [], []
    for item in [payload["LocalFacadePlacements"], *children_by_name(payload["FacadeBatches"]).values()]:
        value = item.find(VALUE)
        recipe = json.loads(value.text)
        rows = recipe["modules"] if isinstance(recipe, dict) else recipe
        new_rows = []
        for row in rows:
            if row["id"] in STOCK:
                if row["wall"] != WALL or row["kit"] != "Inset-StoneTwin":
                    raise ValueError("The two stock opening targets drifted")
                removed.append(row["id"])
                continue
            if row.get("wall") != WALL or row["kit"] != "BaseCourse":
                new_rows.append(row)
                continue
            xz = np.array(row["xyz"])[[0, 2]]
            center = float((xz-ORIGIN)@ALONG)
            kit_width_m = 4*SCALE
            half = row["widthScale"]*kit_width_m/2
            pieces = [(center-half, center+half)]
            for bay, radius, _, _ in BAYS:
                low, high = bay-radius-.25, bay+radius+.25
                pieces = [(a, b) for left, right in pieces for a, b in
                          ([(left, right)] if right <= low or left >= high else
                           [(left, low), (high, right)]) if b-a > .015]
            if pieces == [(center-half, center+half)]:
                new_rows.append(row)
                continue
            trimmed.append(row["id"])
            for index, (left, right) in enumerate(pieces):
                moved = xz+((left+right)/2-center)*ALONG
                new_rows.append({**row, "id": f"{row['id']}-gallery-{index}",
                                 "widthScale": (right-left)/kit_width_m,
                                 "xyz": [float(moved[0]), row["xyz"][1], float(moved[1])]})
        if new_rows != rows:
            edits.append((value, {**recipe, "modules": new_rows} if isinstance(recipe, dict) else new_rows))
    if set(removed) != STOCK or len(removed) != len(STOCK):
        raise ValueError("Expected the two stock inset modules")
    if sorted(trimmed) != [f"trim-{WALL}-base-0-{i}" for i in (2, 3, 4)]:
        raise ValueError(f"Unexpected base-course overlap: {trimmed}")
    for value, recipe in edits:
        value.text = json.dumps(recipe, separators=(",", ":"), allow_nan=False)
    return sorted(removed), sorted(trimmed)


def replay_old_art_gallery(place, destination=None):
    """Write the native patch to an unused output, or stage an in-place integration."""
    place = Path(place)
    destination = Path(destination) if destination is not None else place
    if destination != place and (destination.exists() or destination.with_name("conversion.json").exists()):
        raise FileExistsError(destination)
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())["ReplicatedStorage"]
    payload = children_by_name(children_by_name(storage)["WorldbloxPreview"])
    manifest = payload["manifest"].find(VALUE)
    metadata = json.loads(manifest.text)
    conversion = place.with_name("conversion.json")
    if json.loads(conversion.read_text()) != {"place": place.name, **metadata}:
        raise ValueError("The source conversion sidecar differs from the place")
    arrays = children_by_name(payload["Geometry"])
    rows = metadata["meshes"]
    host, = [row for row in rows if row["node"] == HOST]
    if metadata["metersPerStud"] != SCALE or KEY in arrays:
        raise ValueError("Unexpected place scale or patch already applied")
    if sha256(native_blob(arrays[host["key"]])).hexdigest() != HOST_HASH:
        raise ValueError("The Old Art Gallery east host geometry changed")
    terrain = [(geometry_columns(row, native_blob(arrays[row["key"]]))[0]+row["center"])*SCALE
               for row in rows if row["node"] == f"{TILE}_ground"
               and np.max(np.abs(np.array(row["center"])[[0, 2]]*SCALE-ORIGIN)) < 35]
    info, blob, measurements = build_bays(terrain)
    removed, trimmed = trim_layout(payload)
    put_bytes(payload["Geometry"], KEY, blob)
    rows.append(info)
    metadata["triangles"] += info["faces"]
    manifest.text = json.dumps(metadata, separators=(",", ":"), allow_nan=False)
    with tempfile.TemporaryDirectory(prefix=".gallery-", dir=destination.parent) as name:
        staged = Path(name)/destination.name
        tree.write(staged, encoding="utf-8", xml_declaration=True)
        check = children_by_name(children_by_name(children_by_name(ET.parse(staged).getroot())[
            "ReplicatedStorage"])["WorldbloxPreview"])
        packed = native_blob(children_by_name(check["Geometry"])[KEY])
        if packed != blob or json.loads(check["manifest"].findtext(VALUE)) != metadata:
            raise ValueError("Native mesh serialization failed readback")
        decoded, *_ = geometry_columns(info, packed)
        if not np.isfinite(decoded).all():
            raise ValueError("Readback contains invalid geometry")
        sidecar = staged.with_name("conversion.json")
        sidecar.write_text(json.dumps({"place": destination.name, **metadata}, indent=2, allow_nan=False)+"\n")
        staged.replace(destination)
        sidecar.replace(destination.with_name("conversion.json"))
    return dict(feature=FEATURE, wall=WALL, native_mesh=info["node"], geometry_key=KEY,
                triangles=info["faces"], packed_sha256=sha256(blob).hexdigest(),
                removed_modules=removed, clipped_base_courses=trimmed, east_bays=measurements,
                scale_m_per_stud=SCALE,
                photos=[
                    "https://www.berkeley.edu/wp-content/uploads/2024/04/artgallery.jpg",
                    "https://capitalstrategies.berkeley.edu/sites/default/files/oag-web-01.jpg",
                    "https://www.intres.com/wp-content/uploads/2026/07/Switch-Station-8-1024x683.jpg",
                    "https://www.intres.com/wp-content/uploads/2026/07/Switch-Station-8-at-Twilight-1024x683.jpg"],
                limitations="Dimensions estimated by photo rectification to the native east span. "
                            "Brick and glazing depth are visual estimates. Uses the original shell and "
                            "collision, with no portal, mural reconstruction or changes to nearby stock bays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(replay_old_art_gallery(args.source, args.destination), indent=2)+"\n")
