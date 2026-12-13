"""Replay the area 14 readback from the Worldblox repository root."""
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from xml.parsers import expat

import numpy as np
from shapely.geometry import Point
import trimesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
NATIVE = Path("build/berkeley-native-p516")
CASING = NATIVE / "Roblox Studio/Campus"
PLACE = CASING / "Berkeley Campus - Streetscape.rbxlx"
MANIFEST = NATIVE / "Rebuilt/geometry/manifest.json"
sys.path.insert(0, "research/transfer/entrance-relief")
from doorway_returns import extract


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def selected_payloads(path, keys):
    """Stream XML once, keeping and decoding only the requested geometry blobs."""
    parser = expat.ParserCreate()
    stack, payloads = [], {}
    active = None
    capture = None

    def start(tag, attrs):
        nonlocal capture
        stack.append(tag)
        if tag == "string" and (attrs.get("name") == "Name" or
                                (active and attrs.get("name") == "Value")):
            capture = [attrs["name"], []]

    def characters(chars):
        if capture is not None:
            capture[1].append(chars)

    def end(tag):
        nonlocal active, capture
        if tag == "string" and capture:
            field, chunks = capture
            value = "".join(chunks)
            if field == "Name" and value in keys:
                active = (value, len(stack) - 2)
                payloads[value] = []
            elif field == "Value" and active:
                payloads[active[0]].append(value)
            capture = None
        if active and tag == "Item" and len(stack) == active[1]:
            active = None
        stack.pop()

    parser.StartElementHandler, parser.CharacterDataHandler = start, characters
    parser.EndElementHandler = end
    with path.open("rb") as stream:
        parser.ParseFile(stream)
    assert payloads.keys() == keys
    return {key: base64.b64decode("".join(chunks), validate=True)
            for key, chunks in payloads.items()}


def unpack(row, blob, origin, scale):
    vertices, normals, uv, *color = row["counts"]
    offset = (vertices + normals) * 12 + uv * 8 + sum(color) * 4
    points = np.frombuffer(blob, "<f4", vertices * 3).reshape(-1, 3)
    points = (points.astype(float) + row["center"]) * scale + origin
    indices = np.frombuffer(blob, "<u2", offset=offset).reshape(row["faces"], 3, 4 if color else 3)
    return trimesh.Trimesh(vertices=points, faces=indices[:, :, 0], process=False)


def main():
    assignment = next(x for x in json.loads((ROOT / "area-reviews/assignments.json").read_bytes()) if x["id"] == "14")
    meta = json.loads((CASING / "conversion.json").read_bytes())
    manifest = json.loads(MANIFEST.read_bytes())
    scale = meta["metersPerStud"]
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    tiles = assignment["tiles"]
    area = [r for r in meta["meshes"] if any(tile in r["node"] for tile in tiles)]
    selected = [r for r in area if r["node"].startswith("r03_c04_") and
                re.search(r"_(brick|concrete|asphalt|pavers|gravel)_|_ground$|r7981332.*(landmark|doors)", r["node"])]
    payloads = selected_payloads(PLACE, {r["key"] for r in selected})
    meshes = [(r["node"], unpack(r, payloads[r["key"]], origin, scale)) for r in selected]
    grid = Grid(manifest["bounds_wsen"])
    _, scenery, _ = load_map(grid, Path(".cache/osm"))
    door = next(d for ds in scenery.entrances.values() for d in ds if d.node == 12632518271)
    raw = extract(grid, Point(door.origin).buffer(3), "CA_AlamedaCo_3_2021",
                  classes=(0, 1, 2, 6), point_source_ids=True)
    contacts = json.loads(Path("research/transfer/entrance-relief/low-paving-cli-contacts.json").read_bytes())
    previous_sill = next(r["threshold"] for r in contacts["rows"] if r["node"] == door.node)
    delta = raw[:, :2] - door.origin
    side, out = delta @ door.axis, delta @ door.normal
    keep = ((raw[:, 3] == raw[:, 4]) & (abs(raw[:, 2] - previous_sill) < .65) &
            (abs(side) <= door.width / 2 + .25) & (out >= .05) & (out <= 1.55))
    scan = raw[keep]
    sample_distances = np.arange(.08, 4.01, .05)
    stations = np.array([door.origin + a * door.axis + sample_distances[:, None] * door.normal
                         for a in (-.4, 0., .4)])
    points = np.vstack((scan[:, :2], stations.reshape(-1, 2)))
    surfaces = {}
    door_bounds = {}
    for node, mesh in meshes:
        if "r7981332" in node:
            door_bounds.setdefault(node, []).append(mesh.bounds.tolist())
            continue
        material = node.split("_")[2]
        heights = mesh_heights(mesh, points)
        surfaces[material] = np.fmax(surfaces.get(material, np.full(len(points), np.nan)), heights)
    inventory = {}
    for tile in tiles:
        rows = [r for r in area if tile in r["node"]]
        classes = Counter()
        for r in rows:
            node = r["node"]
            for tag in ("foliage", "bark", "brick", "pavers", "concrete", "asphalt", "gravel", "grass", "ground"):
                if "_" + tag in node:
                    classes[tag] += r["faces"]
                    break
        inventory[tile] = {"chunks": len(rows), "faces_by_outdoor_material": dict(classes),
                           "feature_chunks": {fid: sum(bool(re.search(r"_" + fid + r"_", r["node"])) for r in rows)
                                              for fid in assignment["building_ids"]}}
    result = {"native_sha256": digest(PLACE), "conversion_sha256": digest(CASING / "conversion.json"),
              "native_manifest_sha256": digest(MANIFEST), "tile_inventory": inventory,
              "decoded_native_chunks": len(selected), "meters_per_stud": scale,
              "origin_east_up_south_m": origin.tolist(), "door_id": door.node,
              "door_origin_east_south_m": door.origin.tolist(), "side_axis_east_south": door.axis.tolist(),
              "out_axis_east_south": door.normal.tolist(), "door_geometry_bounds_m": door_bounds}
    (OUT / "native-readback.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(OUT / "wheeler-readback.npz", survey=scan, sample_distances=sample_distances,
                        stations=stations, **surfaces)


if __name__ == "__main__":
    main()
