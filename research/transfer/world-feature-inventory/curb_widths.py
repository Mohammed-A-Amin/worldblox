"""Leave one mapped crossing out and predict its curb offsets from other crossings on the same road."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from worldblox.grid import Grid
from worldblox.mapdata import load_map

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("export", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
manifest = json.loads((args.export / "manifest.json").read_bytes())
grid = Grid(manifest["bounds_wsen"])
_, scenery, source = load_map(grid, Path(".cache/osm"))
assert source["responses_sha256"] == json.loads((args.export / "sources.json").read_bytes())["map"]["responses_sha256"]
objects = {}
for url, digest in source["responses_sha256"].items():
    raw = (Path(".cache/osm") / (sha256(url.encode()).hexdigest()[:24] + ".json")).read_bytes()
    assert sha256(raw).hexdigest() == digest
    for obj in json.loads(raw)["elements"]:
        objects[obj["type"], obj["id"]] = obj

roads = {"residential", "service", "tertiary", "primary", "secondary", "unclassified", "living_street", "trunk"}
pairs = []
seen = set()
for crossing in scenery.features:
    if crossing.kind != "road" or crossing.tags.get("footway") != "crossing":
        continue
    line = crossing.centerline
    anchors = []
    for nid in objects["way", int(crossing.id[1:])]["nodes"]:
        node = objects["node", nid]
        if node.get("tags", {}).get("barrier") == "kerb":
            pt = Point(grid.project(node["lon"], node["lat"]))
            if grid.polygon.covers(pt):
                anchors.append((nid, pt))
    if len(anchors) != 2:
        continue
    candidates = []
    for i in scenery.index.query(line, predicate="intersects"):
        road = scenery.features[i]
        if road.kind != "road" or road.tags.get("highway") not in roads:
            continue
        if road.tags.get("layer", "0") != crossing.tags.get("layer", "0"):
            continue
        hit = line.intersection(road.centerline)
        if hit.geom_type == "Point" and not hit.is_empty:
            station = line.project(hit)
            if min(line.project(p) for _, p in anchors) < station < max(line.project(p) for _, p in anchors):
                candidates.append((road, hit))
    if len(candidates) != 1:
        continue
    road, hit = candidates[0]
    ids = frozenset(n for n, _ in anchors)
    if ids & seen or "width" in road.tags:
        continue
    offsets = [pt.distance(road.centerline) for _, pt in anchors]
    if min(offsets) < 1 or max(offsets) > 18:
        continue
    seen.update(ids)
    pairs.append(dict(crossing=crossing.id, road=road.id, station_m=road.centerline.project(hit),
                      curbs=sorted(ids), offsets_m=offsets, prior_m=road.geometry.area/(2*road.centerline.length)))
by_road = defaultdict(list)
for pair in pairs:
    by_road[pair["road"]].append(pair)
scored = []
for group in by_road.values():
    for p in group:
        neighbors = [q for q in group if q is not p and 5 <= abs(q["station_m"] - p["station_m"]) <= 100]
        if not neighbors:
            continue
        nearest = min(neighbors, key=lambda q: abs(q["station_m"] - p["station_m"]))
        guess = float(np.mean(nearest["offsets_m"]))
        errors = [float(np.mean(np.abs(np.asarray(p["offsets_m"]) - h))) for h in (p["prior_m"], guess)]
        scored.append(dict(**p, donor=nearest["crossing"], predicted_half_width_m=guess, errors_m=errors))
summary = dict(eligible_crossings=len(pairs), held_out_crossings=len(scored), distinct_roads=len({r["road"] for r in scored}))
if scored:
    errors = np.array([r["errors_m"] for r in scored])
    summary.update(median_m=np.median(errors,axis=0).tolist(), p90_m=np.quantile(errors,.9,axis=0).tolist(),
                   improved=int((errors[:,1]<errors[:,0]).sum()))
args.output.write_text(json.dumps(dict(summary=summary, pairs=pairs, scored=scored), indent=2) + "\n")
print(summary)
