import base64
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from audit_native_walls import streamed_values
from benchmark_native import once, read

here = Path("build/berkeley-campus-detail/area-reviews/54")
build = here.parent.parent/"ground-photo-campus-v2"
d = read(here/"native-delta.json")
place = once(build)
meta = None
rows = []
for parts, payload in streamed_values(place,{"manifest","LocalFacadePlacements","FacadeBatches"}):
    body=json.loads(payload)
    if parts[0]=="manifest":
        meta=body
    else:
        rows.extend(body["modules"] if parts[0]=="LocalFacadePlacements" else body)
configured = {(row["manifest_mesh"]["node"],row["manifest_mesh"]["chunk"]): row for row in d["replacement_meshes"]}
keys = {info["key"]:info for info in meta["meshes"] if (info["node"],info["chunk"]) in configured}
chunks = defaultdict(list)
for (_,key,chunk), payload in streamed_values(place,{"Geometry"},keys=keys):
    chunks[key].append((chunk,payload))
for key,info in keys.items():
    row=configured[info["node"],info["chunk"]]
    old=base64.b64decode("".join(p for _,p in sorted(chunks[key])),validate=True)
    print(info["node"],"v2 key",key,"base key",row["manifest_mesh"]["key"],
          "geo compatible",sha256(old).hexdigest()==row["old_geometry_sha256"],
          {k:(v,info.get(k)) for k,v in row["manifest_mesh"].items() if k not in {"faces","counts","key"} and v!=info.get(k)})
expected=set(d["suppress_placement_ids"])
visible={p["id"] for p in rows if p["feature"]==d["feature"] and p["tile"]==d["tile"]}
print("original matching placements", len(expected & visible),"expected", len(expected),"miss",expected-visible)
print("roof nodes",[(p["node"],p["key"]) for p in meta["meshes"] if "r21101411" in p["node"] and p["node"].endswith("-roof-finish")])
