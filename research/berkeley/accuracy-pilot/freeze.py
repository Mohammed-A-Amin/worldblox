"""Freeze geographically stratified building groups before opening facade pixels."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

from shapely import Point, union_all

from sites import SITES
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map

ROOT = Path(__file__).resolve().parents[1]
SOUTH_HALL = "w24024509"


def key_for(ident, tags, parents):
    return tags.get("wikidata") or tags.get("name") or parents.get(ident, ident)


def opportunities(grid, poly, rows):
    x, z = poly.centroid.coords[0]
    opportunities = []
    for photo, sequence, _, date, lat, lon, heading, *_ in rows:
        east, south = grid.project(float(lon), float(lat))
        distance = poly.distance(Point(east, south))
        if not 3 <= distance <= 32:
            continue
        bearing = math.degrees(math.atan2(x-east, south-z)) % 360
        angle = abs((bearing - float(heading) + 180) % 360 - 180)
        if angle <= 55:
            opportunities.append((round(distance + angle / 4, 2), photo, sequence, date))
    return sorted(opportunities)[:16]


def freeze(path, cache):
    if path.exists():
        raise FileExistsError(f"Frozen evaluation exists at {path}")
    catalog = ROOT / "kartaview-camera-metadata.json.gz"
    rows = json.loads(gzip.decompress(catalog.read_bytes()))["rows"]
    used = set()
    sites = {}
    for label, bounds in SITES.items():
        grid = Grid(bounds)
        features, _, map_source = load_map(grid, cache / "osm", building_passages=True)
        groups = defaultdict(list)
        for fid, poly, tags in features:
            if fid.split(":")[0] == SOUTH_HALL or tags.get("name") == "South Hall":
                continue
            inside = poly.intersection(grid.polygon)
            if inside.area < 50 or inside.area < .3 * poly.area:
                continue
            groups[key_for(fid, tags, map_source["building_parent_ids"])].append((fid, poly, tags))
        candidates = []
        for key, parts in groups.items():
            if key in used:
                continue
            poly = union_all([x[1] for x in parts])
            tags = max(parts, key=lambda p:p[1].area)[2]
            candidates.append(dict(group=key, ids=sorted(p[0] for p in parts),
                                   name=tags.get("name"), wikidata=tags.get("wikidata"),
                                   area=round(poly.area, 2), photos=opportunities(grid, poly, rows)))
        # Prefer sites with geometrically plausible review views, then group by size.
        candidates.sort(key=lambda d:(not bool(d["photos"]), not bool(d["wikidata"]), -d["area"], d["group"]))
        if len(candidates) < 8:
            raise ValueError(f"{label} has only {len(candidates)} eligible building groups")
        split = candidates[:8]
        used.update(x["group"] for x in split)
        for i, value in enumerate(split):
            value["split"] = ("holdout", "development")[i % 2]
        sites[label] = dict(bounds=bounds, buildings=split, map_hashes=map_source["responses_sha256"])
    reserve = {p[2] for s in sites.values() for v in s["buildings"] if v["split"]=="holdout" for p in v["photos"]}
    for s in sites.values():
        for b in s["buildings"]:
            b["photos"]=[dict(id=p[1], sequence=p[2], date=p[3], score=p[0]) for p in b["photos"]
                         if b["split"]=="holdout" or p[2] not in reserve]
            b["registered_front"] = None
            b["registered_side"] = None
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(sites=sites,reserved_sequences=sorted(reserve),
                          photo_catalog_sha256=hashlib.sha256(catalog.read_bytes()).hexdigest(),
                          rule="4 development and 4 holdout groups per site. Each OSM identity appears once. Holdout sequence IDs are reserved before any images are opened. Camera candidates require registration."))
    print("Frozen 12 development and 12 holdout groups", flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args=parser.parse_args()
    freeze(args.output,args.cache)
