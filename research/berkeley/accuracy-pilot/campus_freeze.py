"""Freeze the campus population, development sample and geographic holdouts."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from shapely import Point, box, union_all

from freeze import opportunities
from sites import SITES
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def identity(fid, tags, parents):
    return tags.get("wikidata") or parents.get(fid, fid).split(":")[0]


def stratum(tags):
    use = tags.get("building", "yes")
    if tags.get("shop") or use in {"retail", "commercial", "mixed_use"}:
        return "commercial"
    if use in {"apartments", "dormitory", "residential", "hotel"}:
        return "multiunit"
    if use in {"house", "detached", "semidetached_house", "terrace"}:
        return "houses"
    if use in {"garage", "garages", "industrial", "warehouse", "service", "roof", "parking"}:
        return "service"
    if use in {"university", "school", "college", "civic", "public", "church", "religious", "museum"}:
        return "institutional"
    return "unclassified"


def inventory(grid, features, source):
    groups = defaultdict(list)
    parents = source["building_parent_ids"]
    for fid, polygon, tags in features:
        if fid.split(":")[0] == "w24024509" or tags.get("name") == "South Hall":
            continue
        if polygon.intersection(grid.polygon).area >= 1:
            groups[identity(fid, tags, parents)].append((fid, polygon, tags))
    records = []
    for key, group in sorted(groups.items()):
        polygon = union_all([p for _, p, _ in group])
        _, _, tags = max(group, key=lambda row: row[1].area)
        center = polygon.intersection(grid.polygon).representative_point()
        minx, minz, maxx, maxz = polygon.bounds
        name = tags.get("name") or next((t["name"] for _, _, t in group if "name" in t), None)
        records.append(dict(
            id=key, ids=sorted(f for f, _, _ in group), name=name, tags=tags,
            stratum=stratum(tags), area_m2=round(polygon.area, 2),
            bounds_m=[minx, minz, maxx, maxz], position_m=[center.x, center.y],
            compactness=round(polygon.area / max(polygon.length ** 2, 1), 4),
            height_tag=tags.get("height"), floor_tag=tags.get("building:levels"),
            tile=f"r{int(center.y/grid.tile_size):02d}_c{int(center.x/grid.tile_size):02d}",
            polygon=polygon,
        ))
    return records


def balanced(rows, limit):
    """Round-robin across use, size, mapped height/levels and footprint form."""
    groups = defaultdict(list)
    for row in rows:
        size = int(np.digitize(row["area_m2"], (80, 240, 850)))
        shape = row["compactness"] > .045
        height = row["tags"].get("building:levels", "")
        height = min(5, int(height)) if height.isdigit() else 0
        tile = row["tile"]
        region = int(tile[1:3]) // 2, int(tile[-2:]) // 3
        groups[row["stratum"], size, shape, height, region].append(row)
    order = lambda value: hashlib.sha256(str(value).encode()).hexdigest()
    queues = [iter(sorted(groups[k], key=lambda r: order(r["id"]))) for k in sorted(groups, key=order)]
    result = []
    for index in range(max(map(len, groups.values()), default=0)):
        for queue in queues:
            row = next(queue, None)
            if row:
                result.append(row)
                if len(result) == limit:
                    return result
    return result


def coverage_frames(grid, polygon, frames):
    # Reserve the entire drive sequence even if its view is too oblique to score.
    center = polygon.representative_point()
    return [frame for frame in frames if polygon.distance(frame[-1]) <= 45
            and abs((np.degrees(np.arctan2(center.x-frame[-1].x, frame[-1].y-center.y))
                     - float(frame[6]) + 180) % 360 - 180) <= 95]


def freeze(output, previous, cache):
    grid = Grid()
    features, _, source = load_map(grid, cache / "osm", building_passages=True)
    rows = inventory(grid, features, source)
    frozen = json.loads(previous.read_bytes())
    existing = [b for site in frozen["sites"].values() for b in site["buildings"] if b["split"] == "holdout"]
    old_ids = {fid for b in existing for fid in b["ids"]}
    old_names = {b["name"] for b in existing if b["name"]}
    pilots = union_all([box(*grid.project(w,n), *grid.project(e,s)) for w,s,e,n in SITES.values()])
    starter_names = {"Wheeler Hall", "Durant Hall", "Soda Hall", "Bauer Wurster Hall",
                     "Wurster Hall", "Alumni House", "Martin Luther King Jr. Student Union",
                     "Valley Life Sciences Building", "Haviland Hall", "Bancroft Library",
                     "Zellerbach Hall", "Moffitt Undergraduate Library", "Barker Hall",
                     "International House", "Giannini Hall"}
    starter_footprints = union_all([r["polygon"] for r in rows if r["name"] in starter_names])
    held_previous = [r for r in rows if set(r["ids"]) & old_ids or r["name"] in old_names]
    held_ids = {r["id"] for r in held_previous}
    sites = []
    for tile in grid.tiles():
        w,n,e,s = tile.bounds
        region = box(w,n,min(w+2*grid.tile_size,grid.width),min(n+2*grid.tile_size,grid.height))
        pool = [row for row in rows if row["id"] not in held_ids
                and region.covers(Point(row["position_m"])) and not row["polygon"].intersects(pilots)]
        if len(pool) >= 6 and not region.intersects(pilots) and not region.intersects(starter_footprints):
            sites.append((len({r["stratum"] for r in pool}), len(pool), tile.key, region, pool))
    holdouts, regions = [], []
    for _, _, tile, region, pool in sorted(sites, key=lambda s: (-s[0], -s[1], s[2])):
        if any(region.distance(other) < grid.tile_size for other in regions):
            continue
        holdouts.extend(balanced(pool, 6))
        regions.append(region)
        if len(regions) == 2:
            break
    if len(holdouts) != 12:
        raise ValueError("Need two disjoint six-building holdout blocks outside the pilot views")
    holdout_ids = {r["id"] for r in holdouts}
    metadata_path = Path(__file__).resolve().parents[1] / "kartaview-camera-metadata.json.gz"
    raw = metadata_path.read_bytes()
    metadata = json.loads(gzip.decompress(raw))["rows"]
    frames = [(*row, Point(*grid.project(float(row[5]), float(row[4])))) for row in metadata]
    reserved = set(frozen["reserved_sequences"])
    for row in held_previous + holdouts:
        reserved.update(frame[1] for frame in coverage_frames(grid, row["polygon"], frames))
    eligible = [r for r in rows if r["id"] not in held_ids | holdout_ids
                and not any(r["polygon"].intersects(region) for region in regions)]
    starters = [r for r in eligible if r["name"] in starter_names]
    development = starters + balanced([r for r in eligible if r not in starters], 60-len(starters))
    if len(development) != 60:
        raise ValueError("Need sixty development buildings")
    dev_ids = {r["id"] for r in development}
    for row in rows:
        key = row["id"]
        row["split"] = ("pilot_holdout" if key in held_ids else "block_holdout" if key in holdout_ids else
                        "development" if key in dev_ids else "population")
        polygon = row.pop("polygon")
        candidates = metadata if "holdout" in row["split"] else [f for f in metadata if f[1] not in reserved]
        row["photo_opportunities"] = [
            dict(id=photo, sequence=seq, capture_date=date, score=round(score, 2))
            for score, photo, seq, date in opportunities(grid, polygon, candidates)
        ] if row["split"] != "population" else []
    result = dict(
        map_hashes=source["responses_sha256"], previous_freeze_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
        camera_catalog_sha256=hashlib.sha256(raw).hexdigest(), bounds=grid.bounds, tiles=grid.rows*grid.cols,
        holdout_blocks_m=[list(r.bounds) for r in regions], previous_holdouts=existing,
        reserved_sequences=sorted(reserved), population=rows,
        counts=dict(Counter(row["split"] for row in rows)),
    )
    write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--cache", default=Path(".cache"), type=Path)
    args = parser.parse_args()
    print(freeze(args.output, args.previous, args.cache)["counts"])
