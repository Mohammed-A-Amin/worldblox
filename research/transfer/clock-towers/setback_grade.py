"""Grade new openings relative to the new solid facade at the same depth."""
from pathlib import Path
import json
from width_grade import checks,tower,params,pixels
from worldblox.export import write_json

out=Path(__file__).with_name("setback-validation.json")
# Frame 130 was labelled after geometry was frozen. Sweep both visible faces.
fresh={"opening":[],"solid":[]}
for lo,hi,intervals in [(284,480,[(310,354),(372,407),(424,458)]),
                        (523,680,[(541,566),(584,612),(629,653)])]:
    for x in range(lo,hi,3):
        if any(abs(x-e)<=3 for pair in intervals for e in pair):
            continue
        cls="opening" if any(a<x<b for a,b in intervals) else "solid"
        fresh[cls].append((x-250,465-200))
result={}
for label,opening,solid in [("no_setback","berkeley-belfry-width","berkeley-clock-tower-shared"),
                           ("setback","berkeley-belfry-setback-arches","berkeley-belfry-setback-solid")]:
    carved,_=tower(Path("build") / opening)
    closed,_=tower(Path("build") / solid)
    result[label]=checks.pixel_test(params,carved,frame_ids=(100,190,250,280,160,130),
                                   extra_labels={160:pixels,130:fresh},solid_mesh=closed)
write_json(out,result)
for label,rows in result.items():
    print(label,[(f,r["opening"]["opened"],r["solid"]["opened"]) for f,r in rows.items()])
