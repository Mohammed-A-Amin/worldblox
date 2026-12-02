"""Read the assembled trial back and evaluate fixed sparse views and fresh facade transects."""
import json
from pathlib import Path
import corner_check as checks
from check_bays import tower
from worldblox.export import write_json

params=json.loads(Path(__file__).with_name("cornice-alignment.json").read_text())["results"]["ledge_aligned"]["parameters"]
# Original wide-crop coordinates. Two new rows on frame 160, skipping an edge margin of 3 px.
edges={500:[(256,311),(331,382),(403,452)],550:[(263,315),(335,387),(406,455)]}
pixels={"opening":[],"solid":[]}
for y,intervals in edges.items():
    for x in range(223,489,4):
        if any(abs(x-edge)<=3 for pair in intervals for edge in pair):
            continue
        group="opening" if any(a<x<b for a,b in intervals) else "solid"
        pixels[group].append((x-250,y-200))

results={}
for label,folder in (("original","berkeley-clock-belfry"),("fitted","berkeley-belfry-width")):
    mesh,_=tower(Path("build")/folder)
    results[label]=checks.pixel_test(params,mesh,frame_ids=(250,280,160),extra_labels={160:pixels})
write_json(Path(__file__).with_name("width-validation.json"),dict(validation=results,frame160_intervals=edges))
print(results)
