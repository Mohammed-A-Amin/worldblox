"""Probe area 15 pavement and the shared Music Buildings walkway in native geometry."""
from collections import Counter
import json
from math import cos, hypot, radians, sin, sqrt, ceil
from pathlib import Path

from inspect_native import META, PLACE, stream_native, triangles

OSM = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
TILES = ("r03_c06", "r03_c07", "r03_c08")


def read(path):
    return json.loads(path.read_text())


def mapper(bounds, height):
    west, south, _, north = bounds
    f = 1 / 298.257223563
    mid = radians((south + north) / 2)
    dx = radians(1) * 6378137 * cos(mid) / sqrt(1 - f * (2 - f) * sin(mid)**2)
    return lambda lon, lat: ((lon - west) * dx, (north - lat) * height / (north - south))


def hits(mesh, x, z):
    for a, b, c in mesh:
        if not (min(a[0], b[0], c[0]) <= x <= max(a[0], b[0], c[0])
                and min(a[2], b[2], c[2]) <= z <= max(a[2], b[2], c[2])):
            continue
        ux, uz = b[0] - a[0], b[2] - a[2]
        vx, vz = c[0] - a[0], c[2] - a[2]
        determinant = ux * vz - uz * vx
        if abs(determinant) < 1e-8:
            continue
        u = ((x - a[0]) * vz - (z - a[2]) * vx) / determinant
        v = (ux * (z - a[2]) - uz * (x - a[0])) / determinant
        if u >= -1e-7 and v >= -1e-7 and u + v <= 1 + 1e-7:
            yield a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1])


def line_samples(points, step):
    yield points[0]
    for a, b in zip(points, points[1:]):
        n = max(1, ceil(hypot(b[0] - a[0], b[1] - a[1]) / step))
        for i in range(1, n + 1):
            yield tuple(x + (y - x) * i / n for x, y in zip(a, b))


def main():
    meta = read(META)
    project = mapper(meta["bounds_wsen"], meta["height_m"])
    elements = read(OSM)["elements"]
    nodes = {e["id"]: project(e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
    ways = {e["id"]: e for e in elements if e["type"] == "way"}
    native, _ = stream_native(PLACE, set())
    entries = [e for e in native["meshes"] if e["node"].startswith("r03_c06_") and
               ("w312354278" in e["node"] or e["node"].split("_")[2] in
                {"ground", "asphalt", "brick", "concrete", "pavers", "foliage", "wood", "metal"})]
    _, blobs = stream_native(PLACE, {e["key"] for e in entries})
    geometry = {e["key"]: triangles(e, blobs[e["key"]], native["metersPerStud"],
                                    meta["assembled_origin_east_up_south_m"]) for e in entries}
    by_tile = {tile: Counter() for tile in TILES}
    points = {tile: Counter() for tile in TILES}
    bounds = {t["id"]: t["bounds_east_south_m"] for t in meta["tiles"] if t["id"] in TILES}
    for tile, (x0,z0,x1,z1) in bounds.items():
        inside = lambda p: x0 <= p[0] < x1 and z0 <= p[1] < z1
        for element in elements:
            tags = element.get("tags", {})
            kind = element["type"]
            if kind == "node" and inside(nodes[element["id"]]):
                if tags.get("natural") == "tree":
                    points[tile]["osm_tree_nodes"] += 1
                if tags.get("entrance"):
                    points[tile]["osm_entrance_nodes"] += 1
            if kind == "way" and tags.get("highway") in {"footway","pedestrian","steps","path"}:
                if any(inside(nodes[n]) for n in element["nodes"] if n in nodes):
                    points[tile]["osm_" + tags["highway"] + "_ways_with_node_inside"] += 1
        for entry in native["meshes"]:
            node = entry["node"]
            if node.startswith(tile + "_"):
                by_tile[tile][node.split("_")[2]] += entry["faces"]
    paths = {}
    for way in (751212251, 751212252, 1318006529, 1318022268, 1365647715):
        samples = []
        for x, z in line_samples([nodes[n] for n in ways[way]["nodes"]], .5):
            levels = {}
            for e in entries:
                node = e["node"]
                key = "roof" if "roof-finish" in node else node.split("_")[2]
                if key not in {"ground", "asphalt", "brick", "concrete", "pavers", "roof"}:
                    continue
                values = levels.setdefault(key, set())
                values.update(round(y, 4) for y in hits(geometry[e["key"]], x, z))
            samples.append({"east_south_m": [x, z], "levels_m": {k: sorted(v) for k,v in levels.items() if v}})
        paths[way] = samples
    result = {"native_triangle_counts_by_material_and_feature": by_tile,
              "mapped_context": points, "paths": paths, "decoded_meshes": len(entries)}
    Path(__file__).with_name("native-probes.json").write_text(json.dumps(result, indent=2) + "\n")
    for way, samples in paths.items():
        print(way, len(samples), Counter(key for s in samples for key in s["levels_m"]))


if __name__ == "__main__":
    main()
