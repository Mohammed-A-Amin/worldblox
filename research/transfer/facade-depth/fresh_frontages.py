"""Select previously unscreened, survey-rich frontages using only mapped data and the primary flight."""
import argparse
import json
from pathlib import Path

import numpy as np

from campus_bands import bands

base=Path("build/berkeley-campus-outline-water")
inventory=Path("build/wall-observability")
here=Path(__file__).parent
meta=json.loads((base/"manifest.json").read_bytes())
items={v["id"]:v for v in meta["features"]}
edges=json.loads((inventory/"edges.json").read_bytes())["features"]
prior=json.loads((here/"campus-bands.json").read_bytes())["proposals"]
excluded={fid for row in prior for fid in row["members"]}
# These previously studied buildings are excluded even where the band screen was silent.
excluded_names={"Evans Hall","Davis Hall","Latimer Hall","South Hall","Giannini Hall"}
rank={}
with np.load(inventory/"primary_lidar.npz") as flight:
    for key,e in edges.items():
        if len(e["members"])!=1 or e["length_m"]<16:continue
        fid=e["members"][0]
        if fid not in items or fid in excluded or items[fid].get("name") in excluded_names:continue
        data=flight[key]
        roofs=[p["min_roof_elevation_m"] for p in items[fid]["pieces"] if p.get("min_roof_elevation_m") is not None]
        if not roofs:continue
        levels=bands(data,e["length_m"],min(roofs))
        if not levels:continue
        score=sum(v["stations"] for v in levels)
        if fid not in rank or score>rank[fid]["score"]:
            rank[fid]=dict(feature=fid,name=items[fid].get("name"),edge=key,score=score)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--offset",type=int,default=0)
args=parser.parse_args()
selection=sorted(rank.values(),key=lambda v:(-v["score"],v["feature"]))[args.offset:args.offset+6]
(here/("fresh-frontages.json" if args.offset==0 else f"fresh-frontages-{args.offset}.json")).write_text(json.dumps(selection,indent=2)+"\n")
print(selection)
