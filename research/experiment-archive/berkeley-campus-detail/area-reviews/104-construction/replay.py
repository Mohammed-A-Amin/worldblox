"""Apply the photo-proportioned closed south pavilion entry to a packed place."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

FEATURE = "w24025041"
HOST = f"r01_c02_{FEATURE}_0_0_0_building"
ORIGIN = np.array([783.0683062573597, 57., 405.1282866519269])
SCALE = 0.28
APEX = np.array([373.629, 270.6035])
CHORD = np.array([[368.033, 268.916], APEX, [379.234, 268.972]])
REMOVED = {
    "facade-w24025041-0-8-1-0",
    "facade-w24025041-0-9-0-0",
}
PHOTO = "https://www.berkeley.edu/wp-content/uploads/2024/04/wellman.jpg"


def children(item):
    return {node.findtext('Properties/string[@name="Name"]'): node for node in item.findall("Item")}


def value(item):
    return item.find('Properties/string[@name="Value"]')


def package(tree):
    return children(children(children(tree.getroot())["ReplicatedStorage"])["WorldbloxPreview"])


def blob(folder):
    return base64.b64decode("".join(value(node).text for _, node in sorted(children(folder).items())), validate=True)


def put(parent, key, data=None):
    item = ET.SubElement(parent, "Item", {"class": "Folder" if data is None else "StringValue"})
    props = ET.SubElement(item, "Properties")
    ET.SubElement(props, "string", name="Name").text = key
    if data is not None:
        ET.SubElement(props, "string", name="Value").text = data
    return item


def arrays(row, data):
    tables = []
    offset = 0
    for count, width, dtype in zip(row["counts"], (3, 3, 2, 4), ("<f4", "<f4", "<f4", "u1")):
        table = np.frombuffer(data, dtype=dtype, count=count * width, offset=offset).reshape(count, width)
        tables.append(table)
        offset += table.nbytes
    index = np.frombuffer(data, dtype="<u2", offset=offset).reshape(row["faces"], 3, len(tables))
    return [table[index[:, :, col]] for col, table in enumerate(tables)]


def ground_height(meta, geometry, x, z):
    point = np.array([x, z])
    hits = []
    for row in meta["meshes"]:
        if row["node"] != "r01_c02_ground":
            continue
        corners = arrays(row, blob(geometry[row["key"]]))[0]
        corners = (corners + row["center"]) * SCALE + ORIGIN
        xz = corners[:, :, [0, 2]]
        mask = ((xz.min(axis=1) <= point) & (xz.max(axis=1) >= point)).all(axis=1)
        for triangle, xy in zip(corners[mask], xz[mask]):
            ab, ac = xy[1:] - xy[0]
            system = np.column_stack((ab, ac))
            if abs(np.linalg.det(system)) < 1e-8:
                continue
            b, c = np.linalg.solve(system, point - xy[0])
            if min(b, c, 1 - b - c) >= -1e-8:
                hits.append(float(triangle[:, 1] @ [1 - b - c, b, c]))
    if not hits:
        raise ValueError("Wellman entry has no native terrain support")
    return max(hits)


def build_arch(sill):
    triangles, colors = [], []
    radius, outer_radius = 1.48, 3.08
    spring = sill + 3.80
    stone = (193, 185, 168, 255)
    shadow = (48, 46, 42, 255)
    wood = (114, 78, 49, 255)

    def world(x, y, depth):
        z = np.interp(APEX[0] + x, CHORD[:, 0], CHORD[:, 1])
        return (APEX[0] + x, y, z + depth)

    def quad(points, depths, color):
        mapped = [world(*point, depth) for point, depth in zip(points, depths)]
        triangles.extend(([mapped[i] for i in (0, 1, 2)], [mapped[i] for i in (0, 2, 3)]))
        colors.extend((color, color))

    for a, b in zip(np.linspace(-radius, radius, 17)[:-1], np.linspace(-radius, radius, 17)[1:]):
        ya, yb = [spring + np.sqrt(max(0, radius**2 - x**2)) for x in (a, b)]
        quad([(a, sill), (b, sill), (b, yb), (a, ya)], [.028] * 4, shadow)
    for side in (-1, 1):
        a, b = sorted((side * radius, side * outer_radius))
        for low, high in zip(np.linspace(sill - .16, spring, 5)[:-1], np.linspace(sill - .16, spring, 5)[1:]):
            quad([(a, low), (b, low), (b, high - .012), (a, high - .012)], [.105] * 4, stone)
        x = side * radius
        quad([(x, sill), (x, spring), (x, spring), (x, sill)], [.028, .028, .105, .105], stone)
        x = side * outer_radius
        quad([(x, sill - .16), (x, spring), (x, spring), (x, sill - .16)], [-.035, -.035, .105, .105], stone)
    angles = np.linspace(0, np.pi, 17)

    def ring(angle, r, rise):
        return r * np.cos(angle), spring + rise * np.sin(angle)

    for a, b in zip(angles[:-1], angles[1:]):
        inner = [ring(t, radius, radius) for t in (a, b)]
        outer = [ring(t, outer_radius, 2.78) for t in (a, b)]
        top = [ring(t, radius, radius) for t in (a + .002, b - .002)]
        crest = [ring(t, outer_radius, 2.78) for t in (a + .002, b - .002)]
        quad([*top, *crest[::-1]], [.105] * 4, stone)
        quad([*inner, *inner[::-1]], [.028, .028, .105, .105], stone)
        quad([*outer, *outer[::-1]], [-.035, -.035, .105, .105], stone)
    for left, right in ((-1.24, -.025), (.025, 1.24)):
        quad([(left, sill), (right, sill), (right, sill + 2.64), (left, sill + 2.64)], [.05] * 4, wood)
    quad([(-radius, sill), (0, sill), (0, sill), (-radius, sill)], [-.04, -.04, .105, .105], stone)
    quad([(0, sill), (radius, sill), (radius, sill), (0, sill)], [-.04, -.04, .105, .105], stone)
    return np.asarray(triangles), np.asarray(colors, dtype="u1")


def encode(triangles, colors):
    points = (triangles - ORIGIN) / SCALE
    center = (points.min(axis=(0, 1)) + points.max(axis=(0, 1))) / 2
    normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    length = np.linalg.norm(normal, axis=1)
    if not np.isfinite(points).all() or (length < 1e-8).any():
        raise ValueError("Degenerate Wellman native geometry")
    normal /= length[:, None]
    values = (
        (points - center).astype("<f4"),
        np.repeat(normal[:, None], 3, axis=1).astype("<f4"),
        np.zeros((*points.shape[:2], 2), dtype="<f4"),
        np.repeat(colors[:, None], 3, axis=1),
    )
    tables, indexes = [], []
    for column in values:
        table, index = np.unique(column.reshape(-1, column.shape[-1]), axis=0, return_inverse=True)
        tables.append(table)
        indexes.append(index.reshape(-1, 3))
    data = b"".join(table.tobytes() for table in tables)
    data += np.stack(indexes, axis=2).astype("<u2").tobytes()
    return data, center.tolist(), [len(table) for table in tables]


def replay_wellman(place, geometry_manifest):
    """Replay in place and return measurements for the integration receipt."""
    place = Path(place)
    if geometry_manifest["meters_per_stud"] != SCALE or not np.allclose(
        geometry_manifest["assembled_origin_east_up_south_m"], ORIGIN, atol=1e-7, rtol=0,
    ):
        raise ValueError("Wellman assembly frame changed")
    tree = ET.parse(place)
    payload = package(tree)
    manifest = value(payload["manifest"])
    meta = json.loads(manifest.text)
    conversion = place.with_name("conversion.json")
    original = conversion.read_bytes()
    if json.loads(original) != {"place": place.name, **meta} or meta["metersPerStud"] != SCALE:
        raise ValueError("Incompatible native place or conversion sidecar")
    folder = payload["Geometry"]
    geometry = children(folder)
    wall, = (row for row in meta["meshes"] if row["node"] == HOST + "-wall-finish")
    if sha256(blob(geometry[wall["key"]])).hexdigest() != "d400d38e04e4f14e52845c3fa175fdc1b4cc34655515f798b2df32caa8d872c1":
        raise ValueError("Wellman native wall differs from the checked host")
    collision, = (row for row in meta["meshes"] if row["node"] == "Collision-" + HOST)
    hosts = arrays(collision, blob(geometry[collision["key"]]))[0]
    hosts = ((hosts + collision["center"]) * SCALE + ORIGIN).reshape(-1, 3)[:, [0, 2]]
    if any(np.linalg.norm(hosts - point, axis=1).min() > .002 for point in CHORD):
        raise ValueError("Wellman south pavilion chord shifted")
    removed = set()
    for batch in children(payload["FacadeBatches"]).values():
        item = value(batch)
        rows = json.loads(item.text)
        selected = {row["id"] for row in rows if row["id"] in REMOVED and row["feature"] == FEATURE}
        if selected:
            if removed & selected:
                raise ValueError("Duplicate procedural entry trim")
            removed |= selected
            item.text = json.dumps([row for row in rows if row["id"] not in selected], separators=(",", ":"))
    if removed != REMOVED:
        raise ValueError("Wellman entry stock trim changed")
    sill = ground_height(meta, geometry, APEX[0], APEX[1] + .10)
    triangles, colors = build_arch(sill)
    data, center, counts = encode(triangles, colors)
    row = dict(node=HOST + "-south-arched-entry", tile=None, key="wellman_south_arch_001",
               chunk=1, center=center, counts=counts, faces=len(triangles), maps={},
               doubleSided=True, walkable=False)
    if row["key"] in geometry:
        raise ValueError("Wellman native patch already exists")
    decoded = arrays(row, data)[0] * SCALE + np.array(center) * SCALE + ORIGIN
    if not np.allclose(decoded, triangles, atol=1e-5, rtol=0):
        raise ValueError("Native geometry round-trip changed Wellman geometry")
    encoded = base64.b64encode(data).decode()
    group = put(folder, row["key"])
    for start in range(0, len(encoded), 65536):
        put(group, f"{start // 65536:05}", encoded[start:start + 65536])
    meta["meshes"].append(row)
    meta["triangles"] += row["faces"]
    manifest.text = json.dumps(meta, separators=(",", ":"))
    with tempfile.TemporaryDirectory(prefix=".wellman-", dir=place.parent) as scratch:
        stage_place = Path(scratch) / place.name
        stage_conversion = Path(scratch) / conversion.name
        tree.write(stage_place, encoding="utf-8", xml_declaration=True)
        stage_conversion.write_text(json.dumps({"place": place.name, **meta}, indent=2) + "\n")
        stage_conversion.replace(conversion)
        try:
            stage_place.replace(place)
        except OSError:
            conversion.write_bytes(original)
            raise
    return {
        "feature": FEATURE, "native_node": row["node"], "triangles": row["faces"],
        "removed_procedural_ids": sorted(removed), "south_host_chord_east_south_m": CHORD.tolist(),
        "terrain_threshold_navd88_m": sill, "photo_estimated_clear_width_m": 2.96,
        "photo_estimated_crown_above_threshold_m": 5.28, "photo_estimated_surround_width_m": 6.16,
        "source_photos": [{"file": "photo-reference/6a22da0bd7b26020.jpg", "url": PHOTO,
                           "sha256": "ddb2ec7f9c73dd07b84763fac56f5dc80d48fd41376c461c93ebafcae38e844d"}],
        "limitations": "Closed exterior relief; dimensions are photo-proportioned against the mapped pavilion. The curved run and ground have native controls, while opening depth, neighboring windows and accessible route lack surveyed controls.",
    }
