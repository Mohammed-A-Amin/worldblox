from pathlib import Path
import json
import numpy as np
from shapely.geometry import box
from returns_fit import extract
from worldblox.grid import Grid
from host import OUT, packed_host, decode, WAY

grid = Grid()
osm = json.loads(Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json").read_bytes())["elements"]
nodes = {e["id"]: e for e in osm if e["type"] == "node"}
for way in [24025430, 1363968732]:
    for e in osm:
        if e["type"] != "way" or e["id"] != way:
            continue
        points = [nodes[n] for n in e["nodes"]]
        x, z = grid.project(np.array([p["lon"] for p in points]), np.array([p["lat"] for p in points]))
        print(way, e.get("tags"), np.column_stack((x, z)).round(3))
_, origin, parts, raw, modules = packed_host()
for info in parts:
    if WAY in info["node"] and info["node"].endswith(("wall-finish", "roof-finish")):
        xyz = decode(info, raw, origin)
        np.save(OUT / (info["node"] + ".npy"), xyz)
own = [row for row in modules if row["feature"] == WAY]
for wall in sorted({row["wall"] for row in own}):
    pts = np.array([row["xyz"] for row in own if row["wall"] == wall]) + origin
    print(wall, len(pts), pts.min(0).round(3), pts.max(0).round(3))
for year, label in [(2021, "CA_AlamedaCo_3_2021"), (2018, "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]:
    dest = OUT / f"survey-{year}.npz"
    if not dest.exists():
        pts = extract(grid, box(550, 665, 589, 732), label,
                      classes=tuple(range(32)), point_source_ids=True)
        np.savez_compressed(dest, points=pts)
    print(year, len(np.load(dest)["points"]))
