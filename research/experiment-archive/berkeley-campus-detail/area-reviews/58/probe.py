"""Sample frozen native geometry and aerial returns in Stanley west-edge frames."""
import base64
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from shapely import Polygon
from audit_native_walls import streamed_values
from benchmark_native import geometry_columns, once
from returns_fit import extract
from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "ground-photo-campus-v2"
FEATURES = ("w24025051.0", "w473598398")
META = json.loads((BUILD / "Rebuilt/geometry/manifest.json").read_text())
ORIGIN = np.asarray(META["assembled_origin_east_up_south_m"])
EDGES = json.loads(Path("build/wall-observability/edges.json").read_text())["features"]

def local(points, edge):
    delta = points[:, :2] - edge["start"]
    return np.column_stack((delta @ edge["axis"], delta @ edge["outward"], points[:, 2]))

def main():
    path = once(BUILD)
    info = {}
    placements = []
    for (kind, *_), payload in streamed_values(path, {"manifest", "LocalFacadePlacements", "FacadeBatches"}):
        value = json.loads(payload)
        if kind == "manifest":
            assert value["metersPerStud"] == META["meters_per_stud"]
            info = {m["key"]: m for m in value["meshes"] if any(f in m["node"] for f in FEATURES)}
        else:
            placements.extend(p for p in (value["modules"] if kind == "LocalFacadePlacements" else value)
                              if p["feature"] in FEATURES or p["feature"] == "w24025051")
    packets = defaultdict(list)
    for (_, key, chunk), value in streamed_values(path, {"Geometry"}, keys=info):
        packets[key].append((chunk, value))
    print("native", [(m["node"], m["faces"]) for m in info.values()], "placements", len(placements))
    raw_tri = {}
    for key, m in info.items():
        blob = base64.b64decode("".join(val for _,val in sorted(packets[key])), validate=True)
        points = (geometry_columns(m, blob)[0] + m["center"]) * META["meters_per_stud"] + ORIGIN
        raw_tri[m["node"]] = points[:, :, [0, 2, 1]]
    (HERE / "native.json").write_text(json.dumps({"nodes": list(info.values()), "placements": placements}, indent=2) + "\n")
    for suffix in ("0005", "0006"):
        edge = EDGES["w24025051-e" + suffix]
        start, axis, outward = map(np.array, (edge["start"], edge["axis"], edge["outward"]))
        end = start + axis * edge["length_m"]
        poly = Polygon([start-axis*2-outward*8, end+axis*2-outward*8,
                        end+axis*2+outward*6, start-axis*2+outward*6])
        flight = {}
        for name in ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"):
            raw = extract(Grid(META["bounds_wsen"]), poly, name, classes=tuple(range(32)), point_source_ids=True)
            flight[name] = np.column_stack((local(raw, edge), raw[:, 3:]))
            print(suffix, name, len(raw), np.unique(raw[:,5], return_counts=True))
        tri = {node: local(points.reshape(-1,3), edge).reshape(-1,3,3) for node, points in raw_tri.items()}
        np.savez_compressed(HERE / (suffix + ".npz"), **flight, **tri)
if __name__ == "__main__":
    main()
