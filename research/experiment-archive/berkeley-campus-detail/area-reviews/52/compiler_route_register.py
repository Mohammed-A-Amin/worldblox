from pathlib import Path
import json
import sys
import numpy as np

from native import HERE, MOUTH, ORIGIN, AXIS, IN
from shapely import Point, Polygon, LineString
from worldblox.grid import Grid
from worldblox.mapdata import load_map

sys.path.insert(0,"research/transfer/return-roofs")
from returns_fit import extract

grid=Grid()
build=HERE.parents[1]/"ground-photo-campus-v2"
features,scenery,_=load_map(grid,Path(".cache/osm"),building_passages=True)
def wall(xy):
    points=np.asarray(xy)-MOUTH
    return np.c_[points@AXIS,points@IN]
def plane(points):
    x,d=np.asarray(points).T
    return MOUTH+x[:,None]*AXIS+d[:,None]*IN
region=Polygon(plane([[-18,-27],[18,-27],[18,18],[-18,18]]))
print("passage",scenery.passage_links.get("w311059210"))
for f in scenery.features:
    if not f.geometry.intersects(region) or f.kind not in {"road","steps","bridge","area","wall"}:
        continue
    geom=f.centerline if f.centerline is not None else f.geometry.boundary
    if geom.geom_type=="MultiLineString": continue
    local=wall(geom.coords)
    if not np.any((abs(local[:,0])<14)&(local[:,1]>-24)&(local[:,1]<15)): continue
    print(f.id,f.kind,f.material,f.tags,"path",local.round(2).tolist())
for year,flight in (("2021","CA_AlamedaCo_3_2021"),("2018","USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")):
    path=HERE/f"compiler-route-{year}.npz"
    if not path.exists():
        raw=extract(grid,region,flight,classes=tuple(range(32)),point_source_ids=True)
        np.savez_compressed(path,points=raw)
    print(year, len(np.load(path)["points"]))
