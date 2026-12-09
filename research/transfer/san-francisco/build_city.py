"""Build a full offline, native San Francisco place with independently replayable cells."""

import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
from xml.etree import ElementTree as ET

import numpy as np
import shapely
from shapely import box, Point
from shapely.geometry import shape

from city_evidence import Elevation, FRAME, ROOT, TILE
from city_tiles import PALETTE, SCALE, draw_tile, initialize, lonlat_bounds, project, query
from worldblox.studio import folder, put

HERE=Path(__file__).resolve().parent
PROFILE=ROOT/"worldblox/data/cities/san-francisco.json"
BOOKMARKS=[
    ("North Beach · Washington Square",-122.4097,37.8005),
    ("Embarcadero · Ferry Building",-122.3946,37.7956),
    ("Financial District",-122.4025,37.7944),
    ("Mission · 24th Street",-122.4180,37.7522),
    ("Castro · Harvey Milk Plaza",-122.4353,37.7626),
    ("Richmond · Clement Street",-122.4713,37.7829),
    ("Golden Gate Park",-122.4788,37.7694),
    ("Sunset · Ocean Beach",-122.5095,37.7597),
    ("Bayview · Third Street",-122.3897,37.7313),
    ("Presidio · Golden Gate Bridge",-122.4744,37.8075),
    ("Treasure Island",-122.3718,37.8172),
    ("Yerba Buena Island",-122.3647,37.8101),
    ("Alcatraz",-122.4234,37.8266),
    ("Farallon Islands",-123.0028,37.6985),
    ("Angel Island · SF portion",-122.4188,37.8624),
]
WORK=None


def compact(obj):
    return json.dumps(obj,separators=(",",":"),ensure_ascii=True)


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def cells_for(geom):
    if geom.is_empty:return
    x0,z0,x1,z1=geom.bounds
    for j in range(math.floor(z0/TILE),math.floor(z1/TILE)+1):
        for i in range(math.floor(x0/TILE),math.floor(x1/TILE)+1):
            if geom.intersects(box(i*TILE,j*TILE,(i+1)*TILE,(j+1)*TILE)):
                yield i,j


def plan(cache):
    src=json.loads((cache/"land.geojson").read_bytes())
    land=project(shape(src["geometry"]))
    cells={ij for p in land.geoms for ij in cells_for(p)}
    db=sqlite3.connect(cache/"features.sqlite")
    # Shoreline piers and transport decks also occupy cells with no dry land.
    for g, in db.execute("SELECT geom FROM features WHERE kind IN ('building','building_part','road','rail','waterway','structure')"):
        geo=shapely.from_wkb(g)
        minx,miny,maxx,maxy=geo.bounds
        a,b=FRAME.project(minx,maxy); c,d=FRAME.project(maxx,miny)
        first=(math.floor(a/TILE),math.floor(b/TILE))
        if first==(math.floor(c/TILE),math.floor(d/TILE)) and first in cells: continue
        cells.update(cells_for(project(geo)))
    dem=Elevation(cache); bookmarks=[]
    for name,lon,lat in BOOKMARKS:
        px,pz=FRAME.project(lon,lat)
        pt=Point(px,pz)
        near=pt.buffer(150)
        options=[]; buildings=[]
        for kind,tags,geom in query(db,"features","t.kind,t.tags,t.geom",lonlat_bounds(near)):
            if kind in {"building","building_part"}:
                buildings.append(project(shapely.from_wkb(geom)))
            if kind!="road":continue
            t=json.loads(tags); h=t.get("highway")
            if h not in {"footway","pedestrian","path","living_street","residential","tertiary","secondary"} or t.get("tunnel")=="yes" or t.get("bridge")=="yes":continue
            g=project(shapely.from_wkb(geom))
            if g.geom_type!="LineString":continue
            pos=g.interpolate(g.project(pt))
            options.append((pos.distance(pt)+(0 if h in {"footway","path","pedestrian"} else 25),pos))
        choose=None
        for _,p in sorted(options,key=lambda item:item[0]):
            if land.covers(p) and not any(poly.buffer(.5).covers(p) for poly in buildings):
                choose=p;break
        if choose is None:
            component=min(land.geoms,key=lambda g:g.distance(pt))
            eligible=component.intersection(pt.buffer(130))
            if eligible.is_empty: eligible=component
            choose=eligible.representative_point()
        xx,zz=choose.coords[0]; h=float(dem.sample(xx,zz))
        bookmarks.append({"name":name,"position":[xx/SCALE,h/SCALE,zz/SCALE]})
    db.close()
    return sorted(cells,key=lambda ij:(ij[1],ij[0])),land,bookmarks


def init_worker(cache,profile,work):
    global WORK
    initialize(cache,profile)
    WORK=work


def tile_id(i,j):return f"x{i}_z{j}"


def compile_one(ij):
    key=tile_id(*ij)
    target=WORK/(key+".json")
    if target.is_file():return key
    record,over,counts=draw_tile(ij)
    stage=target.with_suffix(".partial")
    stage.write_text(compact({"tile":record,"overview":over,"counts":counts}))
    stage.replace(target)
    return key


def encoded(doc):
    raw=compact(doc).encode()
    compressed=subprocess.run(["zstd","-q","-4",f"--stream-size={len(raw)}","--stdout"],input=raw,capture_output=True,check=True).stdout
    return "z:"+base64.b64encode(compressed).decode()


def value(parent,name,text):
    if len(text)<=90000:
        put(parent,name,text)
    else:
        group=folder(parent,"Folder",name)
        for start in range(0,len(text),65536):
            put(group,f"{start//65536:05}",text[start:start+65536])


def script(parent,cls,name,source):
    node=folder(parent,cls,name)
    ET.SubElement(node.find("Properties"),"ProtectedString",name="Source").text=source


def package(out,work,cells,land,bookmarks,src,stats,variant):
    # XML nodes only contain compressed payloads; avoid holding decoded city arrays in RAM.
    root=ET.Element("roblox",version="4")
    folder(root,"Workspace","Workspace")
    storage=folder(folder(root,"ReplicatedStorage","ReplicatedStorage"),"Folder","WorldbloxCity")
    live=[]; totals=Counter(); triangles=Counter(); geographic={}
    for ij in cells:
        key=tile_id(*ij); row=json.loads((work/(key+".json")).read_bytes()); rec=row["tile"]
        if not rec["meshes"]:continue
        i,j=ij
        live.append({"id":key,"center":[(i+.5)*TILE/SCALE,(j+.5)*TILE/SCALE]})
        totals.update(row["counts"])
        for m in rec["meshes"]:
            triangles[m["kind"]]+=len(base64.b64decode(m["c"]))
        geographic[key]=row["counts"]
    allbounds=[float(v/SCALE) for v in land.bounds]
    main=shapely.union_all([p for p in land.geoms if p.bounds[0]>-3000])
    lonlat={b["name"]:[float(v) for v in FRAME.lonlat(b["position"][0]*SCALE,b["position"][2]*SCALE)] for b in bookmarks}
    meta={"version":1,"metersPerStud":SCALE,"tileSizeStuds":TILE/SCALE,"spawn":bookmarks[0]["position"],
          "bookmarks":bookmarks,"spawnLook":[-.5,0,-.86],"bounds":allbounds,"mainlandBounds":[float(v/SCALE) for v in main.bounds],
          "tiles":live,"palette":list(PALETTE.values()),"attribution":"© OpenStreetMap contributors · City and County of San Francisco · U.S. Census Bureau · Mapzen Terrain Tiles"}
    value(storage,"manifest",compact(meta))
    detail=folder(storage,"Folder","Tiles"); overview=folder(storage,"Folder","Overview")
    for tile in live:
        key=tile["id"]; row=json.loads((work/(key+".json")).read_bytes())
        value(detail,key,encoded(row["tile"]))
        if row["overview"]["meshes"]:value(overview,key,encoded(row["overview"]))
    script(storage,"ModuleScript","Runtime",(HERE/"city_runtime.luau").read_text())
    starter=folder(folder(root,"StarterPlayer","StarterPlayer"),"StarterPlayerScripts","StarterPlayerScripts")
    script(starter,"LocalScript","Explore San Francisco","require(game:GetService('ReplicatedStorage'):WaitForChild('WorldbloxCity'):WaitForChild('Runtime')).start()")
    place=out/"San Francisco.rbxlx"
    tmp=place.with_suffix(".partial")
    ET.ElementTree(root).write(tmp,encoding="utf-8",xml_declaration=True);tmp.replace(place)
    receipt=dict(source_revision=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                 inputs=src,variant=variant,process="compiler to native MeshParts with geographically streamed detail",quantization_m=.1,
                 tiles=len(live),candidate_grid_cells=len(cells),triangles_by_kind=dict(triangles),totals=dict(totals),
                 land_area_km2=stats["land_area_km2_utm10n"],land_components=stats["components"],bookmarks_wgs84=lonlat,
                 place_bytes=place.stat().st_size,place_sha256=sha(place))
    (out/"generation.json").write_text(json.dumps(receipt,indent=2)+"\n")
    (out/"tile-counts.json").write_text(compact(geographic))
    print(f"{place}: {len(live)} cells, {sum(triangles.values()):,} detail triangles, {place.stat().st_size/1e6:.1f} MB",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--cache",type=Path,default=ROOT/".cache/san-francisco")
    ap.add_argument("--profile",type=Path,default=PROFILE)
    ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--sample",action="store_true",help="Nine cells around the real spawn for QA")
    args=ap.parse_args()
    cache,out,profile=args.cache.resolve(),args.output.resolve(),args.profile.resolve()
    out.mkdir(parents=True,exist_ok=True)
    cells,land,marks=plan(cache)
    if args.sample:
        pos=marks[0]["position"]; x=int(pos[0]*SCALE//TILE); z=int(pos[2]*SCALE//TILE)
        cells=[(i,j) for i,j in cells if abs(x-i)<=1 and abs(z-j)<=1];marks=marks[:1]
    paths=[profile,HERE/"city_tiles.py",HERE/"city_street_detail.py",HERE/"city_evidence.py",HERE/"city_landmarks.py",HERE/"bridge-decks.geojson",
           cache/"land.geojson",cache/"features.sqlite",cache/"heights/heights.sqlite",cache/"terrain-inventory.json"]
    paths.extend(sorted(HERE.glob("*footprints*.geojson")))
    if json.loads(profile.read_bytes())["families"]:
        paths.extend([HERE/"city_parcel_use.py", cache/"parcel-uses/receipt.json",cache/"parcel-uses/assignments.sqlite"])
    hashes={str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f.name):sha(f) for f in paths}
    work=out/"tile-cache"/hashlib.sha256(compact(hashes).encode()).hexdigest()[:16];work.mkdir(exist_ok=True,parents=True)
    print(f"{len(cells)} selected cells; {args.workers} workers; cache {work.name}",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(cache,profile,work)) as pool:
        for n,_ in enumerate(pool.map(compile_one,cells,chunksize=4),1):
            if n%100==0:print(f"{n}/{len(cells)}",flush=True)
    stats=json.loads((cache/"land.geojson").read_bytes())["properties"]
    package(out,work,cells,land,marks,hashes,stats,"spawn QA" if args.sample else "whole county")


if __name__=="__main__":main()
