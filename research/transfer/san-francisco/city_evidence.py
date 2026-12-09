"""Cache DataSF footprint heights and Tilezen bare-earth samples for the city compiler."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from shapely.geometry import shape

from worldblox.grid import Grid

# This fixes the frame independently of the selected neighborhoods or offshore tiles.
FRAME = Grid((-122.53, 37.70, -122.34, 37.84))
TILE = 256
ZOOM = 14
N = 2**ZOOM
CITY_HEIGHTS = "https://data.sfgov.org/resource/ynuv-fyni.geojson"
DEM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium"
ROOT = Path(__file__).resolve().parents[3]


def fetch(url, dest):
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "Worldblox university project"}), timeout=150) as src:
                data = src.read()
            stage = dest.with_suffix(dest.suffix + ".tmp")
            stage.write_bytes(data)
            stage.replace(dest)
            return dest
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def heights(cache):
    source = cache / "heights"
    source.mkdir(parents=True, exist_ok=True)
    output = source / "heights.sqlite"
    if output.is_file():
        return
    count_url = CITY_HEIGHTS.replace(".geojson", ".json") + "?" + urlencode({"$select": "count(*) as n"})
    count = int(json.loads(fetch(count_url, source/"count.json").read_bytes())[0]["n"])
    batch = 5000

    def page(offset):
        params = {"$select": "sf16_bldgid,hgt_median_m,shape", "$order": "sf16_bldgid",
                  "$limit": batch, "$offset": offset}
        return fetch(CITY_HEIGHTS + "?" + urlencode(params), source / f"{offset:06}.geojson")

    with ThreadPoolExecutor(5) as pool:
        files = list(pool.map(page, range(0, count, batch)))
    stage = source / "heights.new.sqlite"
    stage.unlink(missing_ok=True)
    db = sqlite3.connect(stage)
    db.executescript("CREATE TABLE heights(id TEXT UNIQUE,h REAL,geom BLOB); CREATE VIRTUAL TABLE spatial USING rtree(id,minx,maxx,miny,maxy)")
    seen = 0
    for file in files:
        rows = json.loads(file.read_bytes())["features"]
        for row in rows:
            attrs = row["properties"]
            seen += 1
            try:
                height = float(attrs["hgt_median_m"])
            except (KeyError, ValueError, TypeError):
                continue
            if not 1.5 <= height < 500 or not row.get("geometry"):
                continue
            poly = shape(row["geometry"])
            rowid = db.execute("INSERT INTO heights VALUES(?,?,?)", (attrs["sf16_bldgid"], height, poly.wkb)).lastrowid
            x0,y0,x1,y1 = poly.bounds
            db.execute("INSERT INTO spatial VALUES(?,?,?,?,?)", (rowid,x0,x1,y0,y1))
    if seen != count:
        raise ValueError(f"DataSF pagination returned {seen} of {count} rows")
    db.commit()
    valid = db.execute("SELECT count(*) FROM heights").fetchone()[0]
    db.close()
    stage.replace(output)
    print(f"DataSF {seen} records, {valid} usable heights", flush=True)


def pixels(lon, lat):
    lat = np.radians(lat)
    return ((np.asarray(lon) + 180) / 360 * N * 256 - .5,
            (1 - np.arcsinh(np.tan(lat)) / np.pi) / 2 * N * 256 - .5)


def dem_tile(cache, x, y):
    return fetch(f"{DEM}/{ZOOM}/{x}/{y}.png", cache/"terrain"/str(ZOOM)/str(x)/f"{y}.png")


def prime_terrain(cache, land):
    tiles = set()
    for poly in land.geoms:
        w,s,e,n = poly.bounds
        x0,y0 = pixels(w,n)
        x1,y1 = pixels(e,s)
        for x in range(math.floor(x0/256)-1, math.floor(x1/256)+2):
            for y in range(math.floor(y0/256)-1, math.floor(y1/256)+2):
                tiles.add((x,y))
    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(lambda t: dem_tile(cache,*t), sorted(tiles)))
    records = {str(p.relative_to(cache)): sha256(p.read_bytes()).hexdigest() for p in paths}
    (cache/"terrain-inventory.json").write_text(json.dumps(records,indent=2))
    print(f"Cached {len(paths)} terrain tiles", flush=True)


class Elevation:
    def __init__(self, cache):
        self.cache = cache

    @lru_cache(maxsize=48)
    def image(self, x, y):
        a = np.asarray(Image.open(dem_tile(self.cache,x,y)).convert("RGB"), dtype=np.float32)
        return a[:,:,0]*256 + a[:,:,1] + a[:,:,2]/256 - 32768

    def sample(self, x, z):
        lon,lat = FRAME.lonlat(x,z)
        u,v = pixels(lon,lat)
        u,v = np.broadcast_arrays(u,v)
        ix,iy = np.floor(u).astype(int),np.floor(v).astype(int)
        out = np.zeros(u.shape)
        for du,dv,weight in ((0,0,(1-u+ix)*(1-v+iy)),(1,0,(u-ix)*(1-v+iy)),
                              (0,1,(1-u+ix)*(v-iy)),(1,1,(u-ix)*(v-iy))):
            px,py = ix+du,iy+dv
            keys = (px//256)*N + py//256
            for key in np.unique(keys):
                use = keys == key
                col,row = divmod(int(key),N)
                out[use] += weight[use] * self.image(col,row)[py[use]%256,px[use]%256]
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=["heights","terrain"])
    ap.add_argument("--cache", type=Path, default=ROOT/".cache/san-francisco")
    args = ap.parse_args()
    if args.task == "heights":
        heights(args.cache)
    else:
        prime_terrain(args.cache,shape(json.loads((args.cache/"land.geojson").read_bytes())["geometry"]))
