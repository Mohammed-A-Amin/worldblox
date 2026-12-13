import json, sys
from pathlib import Path
import numpy as np
sys.path[:0]=["research/berkeley/accuracy-pilot","build/berkeley-campus-detail/area-reviews/47"]
from audit_native_walls import streamed_values,read_manifest
from benchmark_native import once
from worldblox.grid import Grid
HERE=Path(__file__).resolve().parent
build=HERE.parents[1]/"ground-photo-campus"
meta=read_manifest(build)
origin=np.array(meta["assembled_origin_east_up_south_m"])
print("origin", origin)
native=once(build)
target="w24025424"
for keys,p in streamed_values(native,{"manifest","LocalFacadePlacements","FacadeBatches"}):
    d=json.loads(p)
    if keys[0]=="manifest":
        for m in d["meshes"]:
            if target in m["node"]: print(m["node"],m["faces"],np.array(m["center"])*.28+origin)
    else:
        for m in d["modules"] if keys[0]=="LocalFacadePlacements" else d:
            if m["feature"]==target: print("module",m["id"],m["wall"],m["xyz"])
grid=Grid(meta["bounds_wsen"])
for p in sorted(Path(".cache/osm").glob("*.json")):
    d=json.loads(p.read_text())
    if "elements" not in d: continue
    ways={e["id"]:e for e in d["elements"] if e["type"]=="way" and e["id"] in (24025424,311059210)}
    if len(ways)!=2: continue
    nodes={e["id"]:e for e in d["elements"] if e["type"]=="node"}
    for id,w in ways.items():
        print(w["tags"])
        print(id,[(n, grid.project(nodes[n]["lon"],nodes[n]["lat"])) for n in w["nodes"]])
    break
for name in ["primary_lidar","evaluation_only_lidar"]:
    d=np.load(f"build/wall-observability/{name}.npz")
    print(name,[(k,v.shape) for k,v in d.items()])
