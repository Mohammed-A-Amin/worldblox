"""Freeze OSM API-shaped snapshots and stock global survey inputs for the detailed city runner.

Use a separate run cache for this PBF-derived data. The neighborhood compiler can then
consume it with its ordinary --cache option, including original map/roof/facade logic.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from worldblox.global_survey import _tile_url, prepare_global_survey
from worldblox.grid import Grid
from worldblox.mapdata import API, _surface_candidate
from worldblox.survey import USER_AGENT, _atomic_bytes

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / ".cache/san-francisco"
DEFAULT_CACHE = SOURCE / "detailed-cache"
PBF_NAME = "norcal-261206.osm-06075.osm.pbf"
PBF_SHA = "c65b09c1fc189785a75e78be54dbf86ae85a1fc92604f09460517018344f30e7"
PBF_DATE = "2026-12-06T21:21:20Z"
SQL = """
CREATE TABLE nodes (id INTEGER PRIMARY KEY, lon REAL, lat REAL, tags TEXT);
CREATE VIRTUAL TABLE tagged_node_bounds USING rtree(id, minx, maxx, miny, maxy);
CREATE TABLE ways (id INTEGER PRIMARY KEY, refs TEXT, tags TEXT);
CREATE VIRTUAL TABLE way_bounds USING rtree(id, minx, maxx, miny, maxy);
CREATE TABLE relations (id INTEGER PRIMARY KEY, members TEXT, tags TEXT);
CREATE VIRTUAL TABLE relation_bounds USING rtree(id, minx, maxx, miny, maxy);
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);
"""
GEOMETRIES = {"n":"node","w":"way","r":"relation"}


def compact(value):
    return json.dumps(value, separators=(",",":"), ensure_ascii=False)


def digest(path):
    with path.open("rb") as f:
        return sha256_file(f)


def sha256_file(f):
    acc=sha256()
    while chunk:=f.read(1024*1024):
        acc.update(chunk)
    return acc.hexdigest()


def _ids(ids):
    values=sorted(set(ids))
    for i in range(0,len(values),500):
        batch=values[i:i+500]
        yield ",".join("?"*len(batch)),batch


def prepare_primitives(source=SOURCE):
    """Build an immutable spatial index of original node coordinates, way refs and relation roles."""
    source=Path(source)
    index=source/"detailed-primitives-v1.sqlite"
    if index.exists():
        return index
    import osmium
    pbf=source/PBF_NAME
    if not pbf.exists():
        raise FileNotFoundError(f"Run city_sources.py with --osmium to create {pbf}")
    with tempfile.TemporaryDirectory(dir=source) as temp:
        dest=Path(temp)/index.name
        with closing(sqlite3.connect(dest)) as db:
            db.executescript(SQL)
            with db:
                proc=osmium.FileProcessor(str(pbf)).with_locations()
                for obj in proc:
                    key=obj.id
                    if obj.is_node():
                        if not obj.location.valid():
                            continue
                        lon,lat=obj.lon,obj.lat
                        tagged=len(obj.tags)>0
                        db.execute("INSERT INTO nodes VALUES(?,?,?,?)",(key,lon,lat,compact(dict(obj.tags)) if tagged else None))
                        if tagged:
                            db.execute("INSERT INTO tagged_node_bounds VALUES(?,?,?,?,?)",(key,lon,lon,lat,lat))
                    elif obj.is_way():
                        pts=[(n.ref,n.lon,n.lat) for n in obj.nodes if n.location.valid()]
                        if not pts:
                            continue
                        refs=[n.ref for n in obj.nodes]
                        xs,ys=list(zip(*[p[1:] for p in pts]))
                        db.execute("INSERT INTO ways VALUES(?,?,?)",(key,compact(refs),compact(dict(obj.tags)) if len(obj.tags) else None))
                        db.execute("INSERT INTO way_bounds VALUES(?,?,?,?,?)",(key,min(xs),max(xs),min(ys),max(ys)))
                    elif obj.is_relation():
                        tags=dict(obj.tags)
                        if not _surface_candidate(tags,building_passages=True):
                            continue
                        members=[dict(type=GEOMETRIES[m.type],ref=m.ref,role=m.role) for m in obj.members]
                        extents=[]
                        for placeholders,ids in _ids(m["ref"] for m in members if m["type"]=="way"):
                            extents.extend(db.execute(f"SELECT minx,maxx,miny,maxy FROM way_bounds WHERE id IN ({placeholders})", ids))
                        if not extents:
                            continue
                        bounds=(min(r[0] for r in extents),max(r[1] for r in extents),
                                min(r[2] for r in extents),max(r[3] for r in extents))
                        db.execute("INSERT INTO relations VALUES(?,?,?)",(key,compact(members),compact(tags)))
                        db.execute("INSERT INTO relation_bounds VALUES(?,?,?,?,?)",(key,*bounds))
                db.executemany("INSERT INTO metadata VALUES(?,?)",[
                    ("source_sha256",PBF_SHA),("source_timestamp",PBF_DATE),("crop_sha256",digest(pbf))])
            if db.execute("PRAGMA integrity_check").fetchone()!=("ok",):
                raise ValueError("Corrupt primitive index")
        dest.replace(index)
    return index


def query_near(db, table, bounds):
    west,south,east,north=bounds
    return [r[0] for r in db.execute(f"SELECT id FROM {table} WHERE maxx>=? AND minx<=? AND maxy>=? AND miny<=?",
                                      (west,east,south,north))]


def pad(grid):
    # Stock load_map includes complete outdoor/context geometry in a ~90 m margin.
    w,s,e,n=grid.bounds
    dx=round(90/max(10,111320*math.cos(math.radians((s+n)/2))),4)
    return ((w-dx+180)%360-180,s-.0009,(e+dx+180)%360-180,n+.0009)


def api_name(bounds):
    # Match the cache key in worldblox.mapdata._map_boxes exactly.
    numbers=[f"{x:.6f}" for x in bounds]
    return API+"/map.json?bbox="+",".join(f"{float(x):.4f}" if abs(float(x)-round(float(x),4))<1e-8 else x for x in numbers)


def prepare_map(grid,cache=DEFAULT_CACHE,source=SOURCE):
    cache=Path(cache); source=Path(source)
    bounds=pad(grid); url=api_name(bounds)
    if (bounds[2]-bounds[0])*(bounds[3]-bounds[1])>.2:
        raise ValueError("Choose a shorter district for the stock OSM API cache layout")
    dest=cache/"osm"/(sha256(url.encode()).hexdigest()[:24]+".json")
    if dest.exists():
        # A live OSM response may already have this URL in another working cache.
        with dest.open("rb") as f:
            header=f.read(500)
        if b'"worldblox_source"' not in header or PBF_SHA.encode() not in header:
            raise ValueError(f"OSM snapshot at {dest} has a different origin. Use a separate detailed district cache.")
        return dest
    index=source/"detailed-primitives-v1.sqlite"
    if not index.exists():
        raise FileNotFoundError(f"Prepare city sources first: {index}")
    with closing(sqlite3.connect(f"file:{index}?mode=ro",uri=True)) as db:
        way_ids=set(query_near(db,"way_bounds",bounds))
        node_ids=set(query_near(db,"tagged_node_bounds",bounds))
        rels=[]; ways=[]; nodes=[]
        for clause,ids in _ids(query_near(db,"relation_bounds",bounds)):
            for rid,raw,tags in db.execute(f"SELECT id,members,tags FROM relations WHERE id IN ({clause}) ORDER BY id",ids):
                members=json.loads(raw)
                way_ids.update(m["ref"] for m in members if m["type"]=="way")
                node_ids.update(m["ref"] for m in members if m["type"]=="node")
                rels.append(dict(type="relation",id=rid,members=members,tags=json.loads(tags)))
        for clause,ids in _ids(way_ids):
            for wid,raw,tags in db.execute(f"SELECT id,refs,tags FROM ways WHERE id IN ({clause}) ORDER BY id",ids):
                references=json.loads(raw)
                node_ids.update(references)
                item=dict(type="way",id=wid,nodes=references)
                if tags:
                    item["tags"]=json.loads(tags)
                ways.append(item)
        for clause,ids in _ids(node_ids):
            for nid,lon,lat,tags in db.execute(f"SELECT id,lon,lat,tags FROM nodes WHERE id IN ({clause}) ORDER BY id",ids):
                item=dict(type="node",id=nid,lon=lon,lat=lat)
                if tags:
                    item["tags"]=json.loads(tags)
                nodes.append(item)
    got={w["id"] for w in ways}
    missing={m["ref"] for r in rels for m in r["members"] if m["type"]=="way"}-got
    if missing:
        raise ValueError(f"PBF is missing {len(missing)} referenced multipolygon member ways for {grid.bounds}")
    header=dict(provider="OpenStreetMap contributors via Geofabrik regional PBF",source_sha256=PBF_SHA,
                source_timestamp=PBF_DATE,bounds=list(grid.bounds),query_extent=bounds)
    data={"version":"0.6","generator":"Worldblox offline OSM district extractor","worldblox_source":header,
          "elements":nodes+ways+rels}
    _atomic_bytes(dest,compact(data).encode())
    return dest


def freeze_rasters(source=SOURCE):
    source=Path(source)
    folder=source/"detailed-rasters"; folder.mkdir(exist_ok=True,parents=True)
    manifest=folder/"catalog.json"
    if manifest.exists():
        return json.loads(manifest.read_bytes())
    # North Beach/mainland and Farallon areas straddle a meridian in the provider grid.
    products=[(layer,lon,37) for layer in ("dem30","dem90") for lon in (-123,-124)]
    products.extend([("cover",-123,36),("cover",-126,36),("relief",-135,30)])
    def get(args):
        url=_tile_url(*args); name=url.split("/")[-1]; dest=folder/name
        try:
            with urlopen(Request(url,method="HEAD",headers={"User-Agent":USER_AGENT}),timeout=45) as response:
                ver=response.headers.get("ETag") or response.headers.get("Last-Modified")
        except HTTPError as exc:
            if exc.code!=404: raise
            return url,dict(available=False,version=None)
        if not dest.exists():
            with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
                temp=Path(f.name)
                try:
                    from shutil import copyfileobj
                    with urlopen(Request(url,headers={"User-Agent":USER_AGENT}),timeout=180) as response:
                        copyfileobj(response,f)
                    f.close(); temp.replace(dest)
                finally:
                    temp.unlink(missing_ok=True)
        return url,dict(available=True,version=ver,path=name,sha256=digest(dest))
    with ThreadPoolExecutor(5) as pool:
        catalog=dict(pool.map(get,products))
    _atomic_bytes(manifest,json.dumps(catalog,indent=2,sort_keys=True).encode())
    return catalog


def prepare_city_sources(source=SOURCE):
    with ThreadPoolExecutor(2) as pool:
        index=pool.submit(prepare_primitives,source); rasters=pool.submit(freeze_rasters,source)
        return index.result(),rasters.result()


def prime_district(grid,cache=DEFAULT_CACHE,source=SOURCE):
    cache=Path(cache); source=Path(source)
    snap=prepare_map(grid,cache,source)
    catalog=json.loads((source/"detailed-rasters/catalog.json").read_bytes())
    def tile(url):
        item=catalog[url]
        location=source/"detailed-rasters"/item.get("path","")
        return item["available"],item["version"],str(location)
    survey=prepare_global_survey(grid,cache/"worldblox",resolve_tile=tile)
    return {"map_snapshot":str(snap),"map_sha256":digest(snap),"osm_pbf_sha256":PBF_SHA,"osm_timestamp":PBF_DATE,
            "osm_pbf_url":"https://download.geofabrik.de/north-america/us/california/norcal/norcal-261206.osm.pbf",
            "terrain_sha256":survey.provenance["snapshot_sha256"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--cache",type=Path,default=DEFAULT_CACHE)
    p.add_argument("--bounds",type=float,nargs=4)
    p.add_argument("--only",choices=["primitives","rasters"])
    args=p.parse_args()
    if args.only=="primitives":
        print(prepare_primitives(args.source))
    elif args.only=="rasters":
        print(json.dumps(freeze_rasters(args.source)))
    else:
        prepare_city_sources(args.source)
        if args.bounds: print(json.dumps(prime_district(Grid(args.bounds),args.cache,args.source)))
if __name__=="__main__":
    main()
