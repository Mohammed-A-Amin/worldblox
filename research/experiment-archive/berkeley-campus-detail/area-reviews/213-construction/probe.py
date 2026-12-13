import json
from pathlib import Path
from collections import Counter

import numpy as np

from benchmark_native import geometry_columns, load_place, once
from worldblox.grid import Grid

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1] / "ground-photo-campus-v21-verified"
manifest = json.loads((BASE / "Rebuilt/geometry/manifest.json").read_text())
grid = Grid(manifest["bounds_wsen"])
origin = np.array(manifest["assembled_origin_east_up_south_m"])
payload, placements, blobs, images, runtime = load_place(once(BASE))
scale = payload["metersPerStud"]
print("origin / scale", origin, scale)
for lon, lat in [(-122.25500, 37.87398), (-122.254804, 37.8738896), (-122.2546257,37.8737677)]:
    east, south = grid.project(lon, lat)
    print("station", lon, lat, east, south)
    findings = []
    for row in payload["meshes"]:
        node = row["node"]
        if "r01_c07" not in node:
            continue
        bounds = (np.asarray(row["center"]) * scale + origin)[[0,2]]
        if np.linalg.norm(bounds - [east,south]) > 160:
            continue
        corners = (geometry_columns(row, blobs[row["key"]])[0]+row["center"])*scale + origin
        xy = corners[:,:,[0,2]]
        hit = ((xy.min(axis=1) <= [east+5,south+5]) & (xy.max(axis=1) >= [east-5,south-5])).all(axis=1)
        if hit.any():
            findings.append((node, row["key"], row.get("material"), hit.sum(), corners[hit,:,1].min(), corners[hit,:,1].max()))
    print(*findings,sep="\n")
print("map-derived entrance nodes", [(row["node"], row["key"]) for row in payload["meshes"] if any(k in row["node"] for k in ("431122970","1013182117","1013182118","1013182108","1013182125","934742"))])
