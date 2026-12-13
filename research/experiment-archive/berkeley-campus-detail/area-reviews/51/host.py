"""Read the exact packed campus host without opening Studio."""
import base64
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import children_by_name, geometry_columns, once
from worldblox.grid import METERS_PER_STUD

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
HOST = OUT.parent.parent / "ground-photo-campus"
WAY = "w24025430"
TILE = "r04_c03"


def packed_host():
    place = once(HOST)
    with place.open("rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    packaged = children_by_name(ET.parse(place).getroot())["ReplicatedStorage"]
    payload = children_by_name(children_by_name(packaged)["WorldbloxPreview"])
    manifest = json.loads(payload["manifest"].findtext("Properties/string[@name='Value']"))
    raw = children_by_name(payload["Geometry"])
    origin = np.array(json.loads((HOST / "Rebuilt/geometry/manifest.json").read_bytes())
                      ["assembled_origin_east_up_south_m"])
    recipe = json.loads(payload["LocalFacadePlacements"].findtext("Properties/string[@name='Value']"))
    for child in children_by_name(payload["FacadeBatches"]).values():
        recipe["modules"].extend(json.loads(child.findtext("Properties/string[@name='Value']")))
    return digest, origin, manifest["meshes"], raw, recipe["modules"]


def decode(info, raw, origin):
    chunks = children_by_name(raw[info["key"]])
    blob = base64.b64decode("".join(c.findtext("Properties/string[@name='Value']") for _, c in sorted(chunks.items())),
                            validate=True)
    xyz = geometry_columns(info, blob)[0].astype(float)
    return (xyz + info["center"]) * METERS_PER_STUD + origin


if __name__ == "__main__":
    digest, origin, parts, raw, modules = packed_host()
    print(digest, origin)
    for info in parts:
        if WAY in info["node"]:
            xyz = decode(info, raw, origin)
            print(info["key"], info["node"], len(xyz), xyz.min(axis=(0,1)), xyz.max(axis=(0,1)))
    if modules:
        print("module format", modules[0])
