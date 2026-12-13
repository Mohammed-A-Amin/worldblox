import json
import mmap
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0,str(AREA))
from inspect_area import digest, heights, read, triangles

detail = Path("build/berkeley-campus-detail")
place = next((detail/"ground-photo-campus-v6-verified").glob("Roblox Studio/**/*.rbxlx"))
meta = read(place.with_name("conversion.json"))
archived = read(AREA/"readback.json")
proposal = read(AREA/"connector-check.json")
origin = np.asarray(proposal["coordinate_transform"]["assembled_origin_absolute_m"])
nodes = {name:[part for part in meta["meshes"] if part["node"] == name]
         for name in [*proposal["baseline_nodes"],"r03_c02_ground"]}
assert all(nodes.values()) and meta["metersPerStud"]==proposal["coordinate_transform"]["meters_per_stud"]
with place.open("rb") as handle,mmap.mmap(handle.fileno(),0,access=mmap.ACCESS_READ) as payload:
    decoded={name:np.concatenate([triangles(payload,part,meta["metersPerStud"],origin)
                                      for part in cohort]) for name,cohort in nodes.items()}
collider=next(k for k in nodes if k.startswith("Collision-"))
points=[p["east_south_m"] for p in archived["bridge_vertical_probes"]]
ceiling=heights(decoded[collider],points)
ground=heights(decoded["r03_c02_ground"],points)
z=np.array([min(h)-max(g) for h,g in zip(ceiling,ground) if h and g])
assert len(z)>0
out={"source_sha256":digest(place), "native_probe_count":len(points),
     "native_paired_underside_and_ground":len(z), "native_collider_hits":sum(bool(h) for h in ceiling),
     "native_ground_hits":sum(bool(h) for h in ground),
     "solid_extends_below_ground":int((z<0).sum()),
     "native_underside_minus_ground_m":[float(z.min()),float(z.max())],
     "native_bridge_roof_m":float(decoded[collider][:,:,1].max()),
     "current_parts":{name:sum(part["faces"] for part in cohort) for name,cohort in nodes.items()},
     "known_crossing_centerlines":archived["bridge_crossing_routes"],
     "existing_bridge_confirmation":"https://bds.berkeley.edu/sites/bds.berkeley.edu/files/pdf/VLSB_BEP-2021.pdf#page=5",
     "decision":"Hold provisional envelope until the structural underside and any supports are measured."}
(HERE/"v6-connector-safety.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
