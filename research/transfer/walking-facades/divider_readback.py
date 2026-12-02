"""Recover divider positions by scanning horizontal rays across the exported glazing."""
import json
from itertools import product
from pathlib import Path

import numpy as np

from bay_dividers import cross_ratio
from opening_readback import readback


if __name__ == "__main__":
    directory=Path(__file__).parent
    items=json.loads((directory/"davis-pane-fit.json").read_bytes())["inferred_openings"]
    item,=[x for x in items if "vertical_dividers" in x]
    l,b,r,t=item["bounds"]
    edge=json.loads(Path("build/wall-observability/edges.json").read_bytes())["features"]["w185769363-e0006"]
    sites=np.arange(l+.10,r-.10,.01)
    probes=[dict(location=[x,b+.53*(t-b)]) for x in sites]
    result={}
    for stage in ("campus-transferred-wall-ledges","campus-transferred-observed-panes"):
        depths=readback(Path("build")/stage,edge,probes)
        indices=np.flatnonzero(np.isclose(depths,.085,atol=.01))
        chunks=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
        centers=[float(np.mean(sites[c])) for c in chunks if len(c)]
        result[stage]=dict(stations_m=centers, cross_ratio=cross_ratio([l,*centers,r]) if len(centers)==2 else None)
    marks=np.array(json.loads((directory/"owner-bay-check.json").read_bytes())["divider_x_at_transom_px"])
    variants=[cross_ratio(marks+delta) for delta in product((-2,2), repeat=4)]
    result["photo_reference"]=dict(measured=cross_ratio(marks),two_pixel_range=[min(variants),max(variants)])
    print(json.dumps(result,indent=2))
