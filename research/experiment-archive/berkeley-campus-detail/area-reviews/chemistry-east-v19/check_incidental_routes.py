"""Check for mapped lower routes under the new Chemistry edge."""
import json
from pathlib import Path
from shapely import LineString, Point

from native_chemistry_edge import WIDTH
from profile import HERE,route_data
from chemistry_plaza_controls import OSM,scene_map

grid,*_=scene_map()
raw=json.loads(OSM.read_bytes())["elements"]
projected={p["id"]:grid.project(p["lon"],p["lat"]) for p in raw if p["type"]=="node"}
route,_=route_data()
inside=route.buffer(WIDTH,cap_style="flat")
records=[]
for w in raw:
    if w["type"]!="way" or len(w["nodes"])<2:
        continue
    tags=w.get("tags",{})
    if not tags.get("highway") or tags.get("area")=="yes":
        continue
    line=LineString([projected[i] for i in w["nodes"]])
    li=inside.intersection(line)
    if li.is_empty or li.length<.025:
        continue
    records.append({"way":w["id"],"overlap_m":li.length,
                    "junction_on_loop":any(route.distance(Point(p))<.003 for p in line.coords),
                    "tags":tags})
(HERE/"mapped-route-overlap.json").write_text(json.dumps(records,indent=2)+"\n")
print(json.dumps(records,indent=2))
