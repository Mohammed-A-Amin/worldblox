"""Stream the native XML, retaining only the manifest and requested mesh blobs."""
import base64
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

ROOT = Path("build/berkeley-native-p516")
PLACE = next(ROOT.glob("Roblox Studio/**/*.rbxlx"))
META = ROOT / "Rebuilt/geometry/manifest.json"


def stream_native(path, wanted):
    stack = []
    blobs = {}
    manifest = None
    for event, element in ET.iterparse(path, ("start", "end")):
        if event == "start":
            if element.tag == "Item":
                stack.append({"name": None, "value": None, "chunks": {}})
            continue
        if element.tag == "string" and stack:
            key = element.get("name")
            if key == "Name":
                stack[-1]["name"] = element.text
            if key == "Value" and any(item["name"] in wanted or item["name"] == "manifest" for item in stack):
                stack[-1]["value"] = element.text
        if element.tag == "Item":
            item = stack.pop()
            name, value = item["name"], item["value"]
            if name == "manifest" and value and manifest is None:
                manifest = json.loads(value)
            if name in wanted and item["chunks"]:
                blobs[name] = base64.b64decode("".join(item["chunks"][key] for key in sorted(item["chunks"])), validate=True)
            if stack and stack[-1]["name"] in wanted and value:
                stack[-1]["chunks"][name] = value
        element.clear()
    return manifest, blobs


def triangles(entry, blob, scale, origin):
    count = entry["counts"][0]
    center = entry["center"]
    points = [tuple((point[i] + center[i]) * scale + origin[i] for i in range(3))
              for point in struct.iter_unpack("<3f", blob[:count * 12])]
    offset = sum(count * stride for count, stride in zip(entry["counts"], (12, 12, 8, 4)))
    stride = len(entry["counts"])
    indices = struct.unpack_from("<" + "H" * entry["faces"] * 3 * stride, blob, offset)[::stride]
    return [tuple(points[index] for index in indices[i:i + 3]) for i in range(0, len(indices), 3)]
