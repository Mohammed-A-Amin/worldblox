"""Measure continuity at shared edges directly from archived native ground mesh vertices."""

import argparse
import base64
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from worldblox.grid import Grid

# Positions are packed as float32 offsets in studs. This tolerance is in meters.
COORD_TOLERANCE_M = 0.001
SIDES = (("west", 0), ("east", 0), ("north", 2), ("south", 2))


def item_name(item):
    return item.findtext("Properties/string[@name='Name']")


def child(item, name):
    return next(c for c in item.iterfind("Item") if item_name(c) == name)


def ground_edges(directory, frame):
    record = json.loads((directory / "district.json").read_bytes())
    w, s, e, n = record["bounds_wsen"]
    x0, z0 = frame.project(w, n)
    x1, z1 = frame.project(e, s)
    targets = dict(west=x0, east=x1, north=z0, south=z1)
    origin = np.asarray(record["shared_origin_studs"])
    scales = np.asarray(record["local_to_shared_scale"])
    m_per_stud = record["meters_per_stud"]
    with subprocess.Popen(["zstd", "-dcq", "--", directory / "place.rbxlx.zst"], stdout=subprocess.PIPE) as proc:
        document = ET.parse(proc.stdout).getroot()
        if proc.wait():
            raise ValueError(f"Cannot decompress {directory}")
    preview = child(child(document, "ReplicatedStorage"), "WorldbloxPreview")
    manifest = json.loads(child(preview, "manifest").findtext("Properties/string[@name='Value']"))
    geometry = {item_name(item): item for item in child(preview, "Geometry").iterfind("Item")}
    profiles = {side: {} for side, _ in SIDES}
    num_ground = 0
    lo = np.full(3, np.inf)
    hi = -lo
    for mesh in manifest["meshes"]:
        if not re.fullmatch(r"r\d+_c\d+_ground", mesh["node"]):
            continue
        num_ground += 1
        # Ground is a closed shell with an underside two meters below the top.
        # Keep the greatest height at each horizontal post to recover the actual surface.
        chunks = sorted(geometry[mesh["key"]].iterfind("Item"), key=item_name)
        packed = "".join(chunk.findtext("Properties/string[@name='Value']") for chunk in chunks)
        count = mesh["counts"][0] * 3
        # Position table is the first section, padded to a full base64 quartet.
        positions = np.frombuffer(base64.b64decode(packed[:(count * 4 + 2) // 3 * 4], validate=True),
                                  dtype="<f4", count=count).reshape(-1, 3)
        shared = ((positions + mesh["center"]) * scales + origin) * m_per_stud
        lo = np.minimum(lo, shared.min(axis=0))
        hi = np.maximum(hi, shared.max(axis=0))
        for side, axis in SIDES:
            posts = shared[np.abs(shared[:, axis] - targets[side]) < COORD_TOLERANCE_M]
            for station, height in posts[:, [2 - axis, 1]]:
                key = round(float(station), 3)
                profiles[side][key] = max(profiles[side].get(key, -np.inf), float(height))
    extents = [float(v) for v in (x0, z0, x1, z1)]
    deviations = np.abs(np.array([lo[0], lo[2], hi[0], hi[2]]) - extents)
    if not num_ground or not np.all(deviations < COORD_TOLERANCE_M):
        raise ValueError(f"{directory.name} terrain differs from the selected rectangle by {deviations} meters")
    edges = {}
    for side, axis in SIDES:
        stations = sorted(profiles[side].items())
        start, end = (z0, z1) if axis == 0 else (x0, x1)
        if not stations or abs(stations[0][0] - start) > COORD_TOLERANCE_M or abs(stations[-1][0] - end) > COORD_TOLERANCE_M:
            raise ValueError(f"{directory.name} ground does not span its entire {side} edge")
        if not np.all(np.diff(np.array(stations)[:, 0]) < 4.50):
            raise ValueError(f"{directory.name} has missing ground posts at its {side} edge")
        edges[side] = stations
    return {"id":record["id"], "place_sha256":record["place_sha256"], "edges":edges, "ground_chunks":num_ground,
            "ground_bounds_east_up_south_m": [lo.tolist(), hi.tolist()], "max_horizontal_extent_error_m":float(deviations.max())}


def compare(a, b):
    a, b = np.asarray(a), np.asarray(b)
    # A difference between two linear profiles reaches its max at a post of either profile.
    x = np.union1d(a[:, 0], b[:, 0])
    error = np.abs(np.interp(x, a[:, 0], a[:, 1]) - np.interp(x, b[:, 0], b[:, 1]))
    i = int(np.argmax(error))
    return {"max_m":float(error[i]), "at_station_m":float(x[i]), "posts":len(x),
            "sum_abs_m":float(error.sum()), "posts_above_10cm":int(np.count_nonzero(error > .10))}


def run(city, report, districts=None):
    plan = json.loads((city / "selection.json").read_bytes())
    frame = Grid(plan["frame_bounds_wsen"])
    planned = {r["id"] for r in plan["districts"]}
    selected = set(districts) if districts is not None else planned
    if selected - planned:
        raise ValueError(f"Unplanned district IDs: {sorted(selected - planned)}")
    cache = city / "ground-edge-evidence-v1"
    cache.mkdir(exist_ok=True)
    profiles = {}
    for key in sorted(selected):
        record = city / "districts" / key / "district.json"
        if not record.is_file():
            continue
        district = json.loads(record.read_bytes())
        dest = cache / f"{district['id']}.json"
        profile = json.loads(dest.read_bytes()) if dest.exists() else None
        if not profile or profile["place_sha256"] != district["place_sha256"]:
            profile = ground_edges(record.parent, frame)
            dest.with_suffix(".tmp").write_text(json.dumps(profile, separators=(",", ":")))
            dest.with_suffix(".tmp").replace(dest)
        profiles[profile["id"]] = profile
    pairs = []
    for key, profile in profiles.items():
        x, z = map(int, re.fullmatch(r"x(-?\d+)_z(-?\d+)", key).groups())
        for adj, side, opposite in [(f"x{x+1}_z{z}", "east", "west"), (f"x{x}_z{z+1}", "south", "north")]:
            if adj in profiles:
                diff = compare(profile["edges"][side], profiles[adj]["edges"][opposite])
                pairs.append({"a":key, "b":adj, "edge":side, **diff})
    pairs.sort(key=lambda p: -p["max_m"])
    posts = sum(p["posts"] for p in pairs)
    info = {"scope":"selected districts" if districts is not None else "whole city",
            "selected_ids":sorted(selected), "expected_districts":len(selected), "decoded_districts":len(profiles),
            "ground_chunks_decoded":sum(p["ground_chunks"] for p in profiles.values()),
            "max_horizontal_extent_error_m":max((p["max_horizontal_extent_error_m"] for p in profiles.values()), default=None),
            "neighbor_pairs":len(pairs), "pairs_above_10cm":sum(p["max_m"]>.10 for p in pairs),
            "posts_compared":posts, "posts_above_10cm":sum(p["posts_above_10cm"] for p in pairs),
            "mean_absolute_difference_m":sum(p["sum_abs_m"] for p in pairs)/posts if posts else None,
            "max_vertical_difference_m":pairs[0]["max_m"] if pairs else None, "pairs":pairs}
    report.write_text(json.dumps(info, indent=2)+"\n")
    return {key:value for key,value in info.items() if key!="pairs"}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--districts", nargs="+", help="Verify just these frozen district IDs")
    args=parser.parse_args()
    print(json.dumps(run(args.city, args.output, args.districts), indent=2))
