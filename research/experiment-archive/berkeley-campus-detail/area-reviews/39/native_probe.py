"""Read selected position tables from the packed refined place, without changing it."""
import base64
import hashlib
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "refined"
OWNERS = ("w24024501", "w874446647", "w874446648")


def payloads(place, keys):
    stack = []
    for event, item in ET.iterparse(place, events=("start", "end")):
        if event == "start":
            stack.append([item, None, []])
            continue
        _, name, parts = stack.pop()
        if item.tag == "string":
            if item.get("name") == "Name":
                stack[-2][1] = item.text
            if item.get("name") == "Value" and len(stack) > 3:
                if stack[-3][1] in keys and stack[-4][1] == "Geometry":
                    stack[-2][2].append(item.text)
        if item.tag == "Item" and len(stack) > 1:
            if stack[-1][1] in keys and stack[-2][1] == "Geometry":
                stack[-1][2].append((name, parts[0]))
            elif stack[-1][1] == "Geometry" and name in keys:
                yield name, base64.b64decode("".join(value for _, value in sorted(parts)), validate=True)
        if stack:
            stack[-1][0].remove(item)


def main():
    place, = BUILD.glob("Roblox Studio/**/*.rbxlx")
    config = json.loads(place.with_name("conversion.json").read_text())
    manifest = json.loads((BUILD / "Rebuilt/geometry/manifest.json").read_text())
    origin = manifest["assembled_origin_east_up_south_m"]
    scale = config["metersPerStud"]
    entries = {
        mesh["key"]: mesh for mesh in config["meshes"]
        if any(f"_{owner}_" in mesh["node"] for owner in OWNERS)
        and mesh["node"].endswith(("-wall-finish", "-roof-finish", "_mapped_doors", "_surveyed_wall_bands"))
    }
    result = {}
    for key, blob in payloads(place, entries):
        entry = entries[key]
        raw = struct.iter_unpack("<fff", blob[:entry["counts"][0] * 12])
        points = [tuple(round((v + c) * scale + o, 5)
                        for v, c, o in zip(point, entry["center"], origin)) for point in raw]
        result[entry["node"]] = {
            "mesh_key": key,
            "payload_sha256": hashlib.sha256(blob).hexdigest(),
            "bounds_east_up_south_m": [list(map(min, zip(*points))), list(map(max, zip(*points)))],
            "vertices": len(points),
        }
        if entry["node"].endswith("_mapped_doors"):
            result[entry["node"]]["positions_east_up_south_m"] = sorted(set(points))
        if entry["node"].endswith("-wall-finish"):
            result[entry["node"]]["unique_elevations_m"] = sorted({point[1] for point in points})
            result[entry["node"]]["wall_plan_vertices_east_south_m"] = sorted({(x, z) for x, _, z in points})
    assert len(result) == len(entries)
    (HERE / "native-controls.json").write_text(json.dumps({
        "place": str(place.relative_to(BUILD.parents[2])),
        "assembled_origin_east_up_south_m": origin,
        "meters_per_stud": scale,
        "meshes": result,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
