"""Read two selected walls from the refined packed place using the standard library."""
import base64
from collections import Counter
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

DETAIL = Path("build/berkeley-campus-detail/refined")
PLACE = DETAIL / "Roblox Studio/Campus"
EDGE_IDS = ("r21101411-e0003", "w24024349-e0002")


def read(path):
    return json.loads(path.read_text())


def unpack(keys):
    found = {}
    key = None
    parts = []
    for _, element in ET.iterparse(next(PLACE.glob("*.rbxlx")), events=("end",)):
        if element.tag == "Properties":
            name = element.findtext('string[@name="Name"]')
            if name in keys:
                key, parts = name, []
            elif key and (value := element.findtext('string[@name="Value"]')):
                parts.append((name, value))
            element.clear()
        elif element.tag == "Item":
            if key and element.attrib["class"] == "Folder":
                found[key] = base64.b64decode("".join(value for _, value in sorted(parts)), validate=True)
                key = None
                if found.keys() == keys:
                    return found
            element.clear()
    raise ValueError("Missing selected packed geometry")


def main():
    manifest = read(DETAIL / "Rebuilt/geometry/manifest.json")
    edges = read(Path("build/wall-observability/edges.json"))["features"]
    entries = read(PLACE / "conversion.json")["meshes"]
    selected = {
        edge_id: [
            entry for entry in entries
            if f'_{edges[edge_id]["feature"]}_' in entry["node"]
            and entry["node"].endswith(("_building-wall-finish", "_building", "_surveyed_wall_bands"))
        ]
        for edge_id in EDGE_IDS
    }
    blobs = unpack({row["key"] for rows in selected.values() for row in rows})
    result = {}
    for edge_id, entries in selected.items():
        edge = edges[edge_id]
        result[edge_id] = {"edge": edge, "native": {}}
        for row in entries:
            points = []
            for local in struct.iter_unpack("<fff", blobs[row["key"]][:12 * row["counts"][0]]):
                x, y, z = [
                    (value + center) * manifest["meters_per_stud"] + origin
                    for value, center, origin in zip(local, row["center"], manifest["assembled_origin_east_up_south_m"])
                ]
                delta = (x - edge["start"][0], z - edge["start"][1])
                station = sum(a * b for a, b in zip(delta, edge["axis"]))
                depth = sum(a * b for a, b in zip(delta, edge["outward"]))
                if abs(depth) < 1.25 and -0.1 <= station <= edge["length_m"] + 0.1:
                    points.append(tuple(round(v, 4) for v in (station, y, depth)))
            result[edge_id]["native"][row["node"]] = {
                "mesh_key": row["key"],
                "station_elevation_outward_m": sorted(set(points)),
                "depth_vertex_counts_m": dict(Counter(round(p[2], 2) for p in points)),
            }
    Path(__file__).with_name("native-controls.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
