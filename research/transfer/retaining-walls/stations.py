"""Sample the high and low sides of oriented OSM ways in a pinned regional snapshot."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString


def mapped_walls(base, grid):
    inputs = json.loads((base / "sources.json").read_bytes())["map"]["responses_sha256"]
    objs = {}
    for url, digest in inputs.items():
        data = (
            Path(".cache/osm") / (sha256(url.encode()).hexdigest()[:24] + ".json")
        ).read_bytes()
        assert sha256(data).hexdigest() == digest
        objs.update({(e["type"], e["id"]): e for e in json.loads(data)["elements"]})
    coords = {
        i: grid.project(e["lon"], e["lat"])
        for (typ, i), e in objs.items()
        if typ == "node"
    }
    for (typ, i), e in sorted(objs.items()):
        t = e.get("tags", {})
        if (
            typ != "way"
            or t.get("barrier") != "retaining_wall"
            or t.get("area") == "yes"
        ):
            continue
        line = LineString([coords[n] for n in e["nodes"]])
        if not line.intersects(grid.polygon):
            continue
        yield "w" + str(i), line, t


def stations(base, grid):
    records = []
    for fid, line, _ in mapped_walls(base, grid):
        for station in np.arange(1, line.length - 1, 2):
            p = np.array(line.interpolate(station).coords[0])
            direction = np.diff(
                [line.interpolate(station + a).coords[0] for a in (-0.25, 0.25)], axis=0
            )[0]
            if np.linalg.norm(direction) < 0.35:
                continue
            left = np.array([direction[1], -direction[0]]) / np.linalg.norm(direction)
            pair = p + np.array([[1.5], [-1.5]]) * left
            if not all(grid.polygon.covers(shapely.Point(x)) for x in pair):
                continue
            records.append(
                {
                    "way": fid,
                    "station": station,
                    "center": p.tolist(),
                    "left": left.tolist(),
                }
            )
    return records
