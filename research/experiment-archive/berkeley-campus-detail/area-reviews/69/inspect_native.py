"""Read target wall triangles from the packed refined place without opening Studio."""
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent
BUILD = OUT.parents[1]
ROOT = BUILD.parents[1]
REFINED = BUILD / "ground-photo-campus-v3-verified"
IDS = ("w24025027",)


def children(parent):
    return {item.findtext('Properties/string[@name="Name"]'): item
            for item in parent.findall("Item")}


def value(item):
    return item.findtext('Properties/string[@name="Value"]')


def main():
    manifest = json.loads((REFINED / "Rebuilt/geometry/manifest.json").read_text())
    origin = manifest["assembled_origin_east_up_south_m"]
    edges = json.loads((ROOT / "build/wall-observability/edges.json").read_text())["features"]
    place, = REFINED.glob("Roblox Studio/**/*.rbxlx")
    root = children(ET.parse(place).getroot())
    package = children(children(root["ReplicatedStorage"])["WorldbloxPreview"])
    payload = json.loads(value(package["manifest"]))
    blobs = children(package["Geometry"])
    result = {"packed_place": str(place.relative_to(ROOT)), "origin_east_up_south_m": origin,
              "meters_per_stud": payload["metersPerStud"], "walls": {}, "nodes": []}
    for entry in payload["meshes"]:
        if entry["node"].startswith("Collision-") or not any(
            target in entry["node"] for target in IDS
        ):
            continue
        node = entry["node"]
        building = next(target for target in IDS if target in node)
        result["nodes"].append(node)
        raw = base64.b64decode("".join(value(part) for _, part in
                                      sorted(children(blobs[entry["key"]]).items())), validate=True)
        p, n, uv, *colors = entry["counts"]
        points = [tuple((v + center) * payload["metersPerStud"] + offset
                        for v, center, offset in zip(xyz, entry["center"], origin))
                  for xyz in struct.iter_unpack("<fff", raw[:12*p])]
        indices = list(struct.iter_unpack("<" + "H" * len(entry["counts"]), raw[12*p+12*n+8*uv+4*sum(colors):]))
        assert len(indices) == 3 * entry["faces"]
        triangles = [[points[indices[j+k][0]] for k in range(3)]
                     for j in range(0, len(indices), 3)]
        for edge in edges.values():
            if edge["feature"] != building:
                continue
            ax, az = edge["axis"]
            nx, nz = edge["outward"]
            sx, sz = edge["start"]
            levels = []
            for triangle in triangles:
                local = [((x-sx)*ax+(z-sz)*az, y, (x-sx)*nx+(z-sz)*nz)
                         for x, y, z in triangle]
                if (max(abs(depth) for _, _, depth in local) < 0.03
                        and min(s for s, _, _ in local) > -0.03
                        and max(s for s, _, _ in local) < edge["length_m"]+0.03
                        and max(y for _, y, _ in local)-min(y for _, y, _ in local) > 0.1):
                    levels.append([[round(v, 5) for v in point] for point in local])
            result["walls"].setdefault(edge["id"], []).extend(levels)
    assert all(any(b in node for node in result["nodes"]) for b in IDS)
    with place.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    result["sha256"] = digest.hexdigest()
    (OUT / "native-readback.json").write_text(json.dumps(result, indent=2) + "\n")
    for key, triangles in result["walls"].items():
        print(key, len(triangles), sorted({round(p[1], 2) for t in triangles for p in t}))


if __name__ == "__main__":
    main()
