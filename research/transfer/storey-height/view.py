"""Choose a street-level view of a changed campus building without survey labels."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

folder=Path("build/berkeley-storey-learned")
manifest=json.loads((folder/"manifest.json").read_text())
origin=np.array(manifest["assembled_origin_east_up_south_m"])
grid=Grid(manifest["bounds_wsen"])
survey=prepare_survey(grid,Path(".cache/worldblox"),source="global")
features,scenery,_=load_map(grid,Path(".cache/osm"))
matches=json.loads((folder/"sources.json").read_text())["map"]["storey_height_trial"]["matches"]
views=[]
for fid,p,t in features:
    if fid not in matches or not t.get("name") or t.get("building")!="university":
        continue
    m=matches[fid]
    if abs(m["rate"]-3.2)<.01:continue
    center=np.array(p.representative_point().coords[0])
    nearby=[q for i,q,_ in features if i!=fid and q.distance(p)<45]
    for way in scenery.features:
        if way.tags.get("highway")!="footway" or way.centerline is None:
            continue
        eye=way.centerline.interpolate(.5,normalized=True)
        distance=eye.distance(p)
        if not 18<=distance<=30:continue
        ray=LineString([eye.coords[0],center])
        if any(q.intersects(ray) for q in nearby):continue
        pos=np.array(eye.coords[0])
        cam=dict(name=t["name"],eye=([pos[0],float(survey.ground(*pos))+1.65,pos[1]]-origin).tolist(),
                 target=([center[0],float(survey.ground(*center))+m["height"]*.45,center[1]]-origin).tolist())
        views.append((abs(distance-24),fid,cam))
views.sort(key=lambda x:x[:2])
(folder/"cameras.json").write_text(json.dumps([views[0][-1]]))
print(views[0][1:])
