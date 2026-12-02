"""Pick repeatable ground-relative pedestrian views across two mapped inner rings."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

base=Path("build/berkeley")
current=Path("build/berkeley-campus-brick-paving")
out=Path("build/berkeley-courtyard-check")
out.mkdir(exist_ok=True)
assembly = out / "campus.glb"
if not assembly.exists():
    assembly.symlink_to((current/"campus.glb").resolve())
assert assembly.resolve() == (current/"campus.glb").resolve()
views=[]
for name in ("Dwinelle Hall","Spieker Aquatics Complex"):
    v={}
    for label,folder in (("before",base),("after",current)):
        m=json.loads((folder/"manifest.json").read_bytes())
        features,*_=load_map(Grid(m["bounds_wsen"]),Path(".cache/osm"))
        ring=next(p.interiors[0] for _,p,t in features if t.get("name")==name and len(p.interiors))
        point,edge=shapely.maximum_inscribed_circle(Polygon(ring),tolerance=.03).coords
        origin=np.array(m["assembled_origin_east_up_south_m"])
        row=next(r for r in m["tiles"] if shapely.box(*r["bounds_east_south_m"]).covers(shapely.Point(point)))
        scene=trimesh.load_scene(folder/row["glb"],process=False)
        transform,key=scene.graph[row["id"]+"_ground"]
        offset=origin+row["translation_in_assembled_m"]+transform[:3,3]
        h=mesh_heights(scene.geometry[key],np.array([point])-offset[[0,2]])[0]+offset[1]-origin[1]
        def pos(xy,height):
            return [xy[0]-origin[0],height,xy[1]-origin[2]]
        v["eye_"+label]=pos(point,h+1.65)
        v["target_"+label]=pos(edge,h+2.5)
    views.append(dict(v,eye=v["eye_after"],target=v["target_after"]))
(out/"cameras.json").write_text(json.dumps(views,indent=2)+"\n")
