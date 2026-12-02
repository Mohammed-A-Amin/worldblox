"""Place cameras on the same plan coordinates in both exports at local eye height."""
import json
import sys
from pathlib import Path
import numpy as np
from shapely.geometry import LineString, Point
from worldblox.mapdata import load_map
from worldblox.grid import Grid
from worldblox.terrain import TerrainFaces

base,after=map(Path,sys.argv[1:3])
landmark=sys.argv[3] if len(sys.argv)>3 else "South Hall"
def meta(folder):
    return json.loads((folder/"manifest.json").read_bytes())
g=Grid(meta(base)["bounds_wsen"])
buildings,scenery,_=load_map(g,Path(".cache/osm"),building_passages=True)
old_origin=np.asarray(meta(base)["assembled_origin_east_up_south_m"])
stair=json.loads(Path("research/transfer/entrance-routes/count-camera.json").read_bytes())[0]
eye=(np.asarray(stair["eye"])+old_origin)[[0,2]]
aim=(np.asarray(stair["target"])+old_origin)[[0,2]]
views=[(stair["way"],eye,aim,.5)]
south=next(p for _,p,t in buildings if t.get("name")==landmark)
target=south.representative_point()
candidates=[]
for feature in scenery.features:
    if feature.kind!="road" or feature.tags.get("highway") not in {"footway","pedestrian","path"} or feature.centerline is None:
        continue
    for d in np.arange(0,feature.centerline.length,3):
        point=feature.centerline.interpolate(d)
        if not 18<=south.distance(point)<=34:
            continue
        ray=LineString([point,target])
        if any(p.intersects(ray) and not p.intersects(south) for _,p,_ in buildings):
            continue
        candidates.append((abs(point.distance(south)-27),point))
point=min(candidates,key=lambda v:v[0])[1]
views.append((landmark,np.array(point.coords[0]),np.array(target.coords[0]),6.))
out=[]
for label,eye,aim,h in views:
    v=dict(name=label)
    for role,folder in [('before',base),('after',after)]:
        origin=np.asarray(meta(folder)["assembled_origin_east_up_south_m"])
        def vec(xy,offset):
            t=next(t for t in g.tiles() if t.bounds[0]<=xy[0]<=t.bounds[2] and t.bounds[1]<=xy[1]<=t.bounds[3])
            y=TerrainFaces(t.bounds,np.load(folder/"terrain"/(t.key+".npy"))).height(xy[None,:])[0]
            return ([xy[0],y+offset,xy[1]]-origin).tolist()
        v["eye_"+role]=vec(eye,1.65)
        v["target_"+role]=vec(aim,h)
    v["eye"],v["target"]=v["eye_after"],v["target_after"]
    out.append(v)
(after/"cameras.json").write_text(json.dumps(out,indent=2)+"\n")
