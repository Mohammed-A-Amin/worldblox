from pathlib import Path
import json
import numpy as np
from shapely import Point
from returns_fit import extract
from worldblox.grid import Grid
from worldblox.mapdata import load_map

out=Path("build/berkeley-campus-detail/area-reviews/47")
grid=Grid()
region=Point(859.3814,338.1026).buffer(7)
_,scenery,source=load_map(grid,Path(".cache/osm"),building_passages=True)
for key, group in scenery.entrances.items():
 for e in group:
  if Point(e.origin).distance(region.centroid)<12:
   print("OSM entrance",key,e)
for label,flight in [("primary","CA_AlamedaCo_3_2021"),("heldout","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")]:
 path=out/(label+"-birge-north.npz")
 if not path.exists():
  points=extract(grid,region,flight,classes=tuple(range(32)),point_source_ids=True,intensity=True)
  np.savez_compressed(path,points=points)
 print(label,len(np.load(path)["points"]))
