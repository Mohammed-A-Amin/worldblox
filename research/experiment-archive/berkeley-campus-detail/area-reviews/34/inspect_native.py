"""Extract selected packed exterior vertices in the campus survey frame."""
import base64
import json
import struct
from pathlib import Path
import xml.etree.ElementTree as ET

BUILD = Path(__file__).resolve().parents[3]
NATIVE = BUILD / "berkeley-campus-detail/refined"
CAMPUS = NATIVE / "Roblox Studio/Campus"
MANIFEST = json.loads((NATIVE / "Rebuilt/geometry/manifest.json").read_text())
KEYS = {"mesh_03487", "mesh_03486", "mesh_03397", "mesh_03396"}


def packed_blobs():
    active = None
    parts = []
    found = {}
    for _, element in ET.iterparse(next(CAMPUS.glob("*.rbxlx")), events=("end",)):
        if element.tag == "Properties":
            name = element.findtext('string[@name="Name"]')
            if name in KEYS:
                active, parts = name, []
            elif active and (value := element.findtext('string[@name="Value"]')):
                parts.append((name, value))
            element.clear()
        elif element.tag == "Item":
            if active and element.attrib["class"] == "Folder":
                found[active] = base64.b64decode(
                    "".join(value for _, value in sorted(parts)), validate=True
                )
                if found.keys() == KEYS:
                    return found
                active = None
            element.clear()
    raise ValueError(f"Missing packed meshes: {KEYS - found.keys()}")


def inspect():
    blobs = packed_blobs()
    rows = json.loads((CAMPUS / "conversion.json").read_text())["meshes"]
    origin = MANIFEST["assembled_origin_east_up_south_m"]
    scale = MANIFEST["meters_per_stud"]
    return {
        row["key"]: [
            tuple((delta + center) * scale + offset
                  for delta, center, offset in zip(point, row["center"], origin))
            for point in struct.iter_unpack("<fff", blobs[row["key"]][:12 * row["counts"][0]])
        ]
        for row in rows if row["key"] in KEYS
    }


if __name__ == "__main__":
    print(json.dumps(inspect()))
