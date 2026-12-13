"""Freeze only Davis-relevant host and kit payload bytes across the complete packed v2 and v3."""
from hashlib import sha256
import json
from pathlib import Path

from benchmark_native import load_place,once

ROOT=Path("build/berkeley-campus-detail")
HERE=ROOT/"area-reviews/62/packed-suppression-review"
HOST="r00_c05_w24024351_0_0_0_building"
BAND="r00_c05_w24024351_0_1_0_surveyed_wall_bands"
NAMES={HOST+"-wall-finish","Collision-"+HOST,BAND,"Kit-Inset-StudioBay"}
IDS={f"facade-w24024351-0-3-4-{i}" for i in range(1,5)}

def compare(folder):
    payload,recipe,buffers,_,_=load_place(once(folder))
    rows={m["node"]:{"sha256":sha256(buffers[m["key"]]).hexdigest(),"center":m["center"],"faces":m["faces"]}
          for m in payload["meshes"] if m["node"] in NAMES}
    placements=sorted((p for p in recipe["modules"] if p["id"] in IDS),key=lambda value:value["id"])
    return {"meshes":rows,"placement_sha256":sha256(json.dumps(placements,sort_keys=True,
             separators=(",",":")).encode()).hexdigest(),"placements":placements}
v2=compare(ROOT/"ground-photo-campus-v2")
v3=compare(ROOT/"ground-photo-campus-v3")
assert v2==v3
(HERE/"guards.json").write_text(json.dumps(v3,indent=2)+"\n")
print(json.dumps(v3,indent=2))
