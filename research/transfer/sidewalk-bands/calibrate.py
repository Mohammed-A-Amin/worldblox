"""Recover signed offsets on roads with separately mapped sidewalks; test transfer by street name."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from shapely.geometry import LineString
from shapely.strtree import STRtree

from worldblox.grid import Grid
from worldblox.mapdata import load_map

def samples(city):
    folder={"berkeley":"berkeley-bike-stands","oakland":"oakland-storey-baseline","cambridge":"cambridge-bike-stands"}[city]
    grid=Grid(json.loads((Path("build")/folder/"manifest.json").read_bytes())["bounds_wsen"])
    _,scenery,_=load_map(grid,Path(".cache/osm"))
    return sample_grid(grid,scenery)

def sample_grid(grid,scenery):
    sidewalks=[f for f in scenery.features if f.kind=="road" and f.tags.get("footway")=="sidewalk" and f.tags.get("layer","0")==f.tags.get("level","0")=="0"]
    index=STRtree([f.centerline for f in sidewalks])
    records=[]
    for f in scenery.features:
        t=f.tags
        if f.kind!="road" or t.get("highway") not in {"residential","unclassified","tertiary","secondary","primary","service","living_street"} or t.get("layer","0")!="0":continue
        line=f.centerline;half=f.geometry.area/(2*line.length)
        for side,sign in (("left",-1),("right",1)):
            tag=t.get("sidewalk:"+side,t.get("sidewalk:both",t.get("sidewalk")))
            if tag!="separate":continue
            offsets=[]
            for station in np.arange(3,line.length-2,3):
                p=line.interpolate(station)
                if not grid.polygon.covers(p):continue
                tangent=np.subtract(line.interpolate(station+1).coords[0],line.interpolate(station-1).coords[0])
                if np.linalg.norm(tangent)<.001:continue
                tangent/=np.linalg.norm(tangent)
                reach=sign*15*np.array([-tangent[1],tangent[0]])
                ray=LineString([p.coords[0],np.asarray(p.coords[0])+reach])
                hits=[]
                for j in index.query(ray,predicate="intersects"):
                    walk=sidewalks[j].centerline
                    hit=walk.intersection(ray)
                    if hit.geom_type!="Point":continue
                    st=walk.project(hit)
                    orient=np.subtract(walk.interpolate(min(walk.length,st+1)).coords[0],walk.interpolate(max(0,st-1)).coords[0])
                    if np.linalg.norm(orient)>.001 and abs(orient@tangent)/np.linalg.norm(orient)>.90:
                        hits.append(p.distance(hit))
                if hits:offsets.append(min(hits)-half-.9)
            if len(offsets)>=3:
                records.append(dict(way=f.id,side=side,street=t.get("name",f.id),stations=len(offsets),gap=float(np.median(offsets))))
    return records

if __name__=="__main__":
    records={city:samples(city) for city in ("berkeley","oakland","cambridge")}
    def fold(r):
        return sha256(r["street"].encode()).digest()[0]%2
    train=[r for r in records["berkeley"] if fold(r)==0]
    gap=max(0,float(np.median([r["gap"] for r in train])))
    report=dict(fitted_gap_m=gap,training_road_sides=len(train),groups={})
    for name,rows in [("berkeley_held_out_streets",[r for r in records["berkeley"] if fold(r)==1]),("oakland",records["oakland"]),("cambridge",records["cambridge"])]:
        if rows:
            g=np.array([r["gap"] for r in rows]);report["groups"][name]=dict(road_sides=len(rows),stations=sum(r["stations"] for r in rows),
                median_abs_center_error_m=[float(np.median(abs(g-trial))) for trial in (0,1.5,gap)])
        else:report["groups"][name]=dict(road_sides=0)
    oakland_gap=float(np.median([r["gap"] for r in records["oakland"]]))
    test=np.array([r["gap"] for r in records["berkeley"] if fold(r)==1])
    report["oakland_to_berkeley"]=dict(fitted_gap_m=oakland_gap,road_sides=len(test),median_abs_center_error_m=float(np.median(abs(test-oakland_gap))))
    Path(__file__).with_name("center-offsets.json").write_text(json.dumps(dict(summary=report,records=records),indent=2)+"\n")
    print(report)
