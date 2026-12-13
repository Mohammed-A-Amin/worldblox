"""Project the dated map pins and sample the packed exterior at the south pin."""
import hashlib
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
HOST = OUT.parents[1] / "ground-photo-campus-v3-verified"
GEOMETRY = HOST / "Rebuilt/geometry"


def load(path):
    return json.loads(path.read_text())


native = load(OUT / "native-readback.json")
assert native["sha256"] == load(HOST / "campus-audit.json")["sha256"]
manifest = load(GEOMETRY / "manifest.json")
west, south, east, north = manifest["bounds_wsen"]
edges = load(ROOT / "build/wall-observability/edges.json")["features"]
cache = ROOT / ".cache/osm/a34cccfeb0fa9cfd8466a8b1.json"
digest = hashlib.sha256(cache.read_bytes()).hexdigest()
assert digest in load(GEOMETRY / "sources.json")["map"]["responses_sha256"].values()
elements = load(cache)["elements"]
way = next(entry for entry in elements if entry["type"] == "way" and entry["id"] == 24025027)
nodes = {entry["id"]: entry for entry in elements if entry["type"] == "node"}
results = {}
for node_id in (9438368513, 9438368514):
    node = nodes[node_id]
    assert node_id in way["nodes"]
    x = (node["lon"] - west) * manifest["width_m"] / (east - west)
    z = (north - node["lat"]) * manifest["height_m"] / (north - south)
    candidates = []
    for edge in edges.values():
        if edge["feature"] != "w24025027":
            continue
        dx, dz = x - edge["start"][0], z - edge["start"][1]
        station = dx * edge["axis"][0] + dz * edge["axis"][1]
        offset = dx * edge["outward"][0] + dz * edge["outward"][1]
        outside = max(-station, station - edge["length_m"], 0)
        candidates.append((math.hypot(offset, outside), edge["id"], station, offset))
    _, edge_id, station, offset = min(candidates)
    results[str(node_id)] = dict(
        tags=node["tags"], edited_utc=node["timestamp"],
        latitude=node["lat"], longitude=node["lon"],
        east_south_m=[round(x, 4), round(z, 4)],
        nearest_edge=edge_id, station_m=round(station, 4),
        outward_offset_m=round(offset, 4),
    )

main = results["9438368513"]
assert main["nearest_edge"] == "w24025027-e0002"
station = main["station_m"]
triangles = native["walls"][main["nearest_edge"]]
sections = {}
for elevation in (81.5, 83.0, 84.5, 86.0):
    hit_count = 0
    for triangle in triangles:
        crossings = []
        for (s1, y1, _), (s2, y2, _) in zip(triangle, triangle[1:] + triangle[:1]):
            if min(y1, y2) <= elevation < max(y1, y2):
                crossings.append(s1 + (s2 - s1) * (elevation - y1) / (y2 - y1))
        if crossings and min(crossings) <= station <= max(crossings):
            hit_count += 1
    sections[str(elevation)] = hit_count

print(json.dumps(dict(
    cache_sha256=digest, mapped_way_edited_utc=way["timestamp"],
    pins=results, sample_station_m=station, sample_wall_triangle_hits=sections,
), indent=2))
