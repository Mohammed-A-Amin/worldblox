"""Join DataSF's August 2026 land-use parcels to untyped OSM buildings for facade selection."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from urllib.parse import urlencode

import numpy as np
import shapely
from shapely.geometry import shape

from city_evidence import fetch


URL = "https://data.sfgov.org/resource/c5ge-t6pj"
AS_OF = "2026-08-17T00:00:00"
CATEGORIES = {"mips":"office", "retail":"retail", "pdr":"industrial", "med":"hospital", "visitor":"hotel"}
PAGE_SIZE = 5000


def eligible(tags):
    return (tags.get("building", "yes") == "yes" and tags.get("building:part", "yes") == "yes"
            and not any(tags.get(k) for k in ("building:use","building:material","start_date","shop",
                "office","amenity","tourism","leisure","man_made","historic","religion","industrial","craft")))


def parcel_class(row):
    if any(str(row.get(k)).lower()=="true" for k in ("open_space","parking_lo","garage")):
        return None
    units=float(row.get("resunits") or 0)
    commercial={k:float(row.get(k) or 0) for k in (*CATEGORIES,"cie")}
    total=sum(commercial.values())
    if units>0:
        if commercial["retail"]>0 and commercial["retail"] >= .8*total:
            return "mixed_use"
        return "house" if units==1 and not total else "residential"
    if total:
        top=max(commercial,key=commercial.get)
        if commercial[top]>=.8*total:
            return CATEGORIES.get(top)
    return None


def load_parcel_uses(cache):
    db_path=cache/"parcel-uses"/"assignments.sqlite"
    with sqlite3.connect(f"file:{db_path}?mode=ro",uri=True) as db:
        return dict(db.execute("SELECT feature_id,use FROM assignments"))


def prepare(cache):
    dest=cache/"parcel-uses"
    dest.mkdir(exist_ok=True, parents=True)
    filtered="data_as_of = '"+AS_OF+"'"
    params={"$where":filtered,"$select":"count(*) as n"}
    num=int(json.loads(fetch(URL+".json?"+urlencode(params),dest/"count.json").read_bytes())[0]["n"])
    if not num:
        raise RuntimeError("DataSF no longer serves the frozen vintage; restore the archived pages")
    def page(offset):
        params={"$where":filtered,"$select":"the_geom,ludb_id,resunits,mips,retail,pdr,med,visitor,cie,open_space,garage,parking_lo",
                "$order":"ludb_id","$limit":PAGE_SIZE,"$offset":offset}
        return fetch(URL+".geojson?"+urlencode(params),dest/f"{offset:06}.geojson")
    with ThreadPoolExecutor(4) as pool:
        pages=list(pool.map(page,range(0,num,PAGE_SIZE)))
    polygons=[]; labels=[]; ids=[]; seen=set(); checksums={}
    for p in pages:
        data=p.read_bytes();checksums[p.name]=sha256(data).hexdigest()
        for feature in json.loads(data)["features"]:
            row=feature["properties"]; ident=row["ludb_id"]
            if ident in seen:
                raise ValueError(f"Duplicate DataSF parcel record {ident}")
            seen.add(ident)
            label=parcel_class(row)
            if feature["geometry"] and label:
                poly=shape(feature["geometry"])
                if not poly.is_valid:poly=shapely.make_valid(poly)
                if poly.area>0:
                    ids.append(ident); labels.append(label);polygons.append(poly)
    if len(seen)!=num:raise ValueError("The downloaded parcel count changed during pagination")
    polygons=np.asarray(polygons,dtype=object)
    tree=shapely.STRtree(polygons);parcel_area=shapely.area(polygons)
    db_path=dest/"assignments.sqlite"
    stage=dest/"assignments.staged.sqlite"
    stage.unlink(missing_ok=True)
    counts=Counter();feature_hash=sha256()
    with sqlite3.connect(f"file:{cache/'features.sqlite'}?mode=ro",uri=True) as src,sqlite3.connect(stage) as out:
        out.execute("CREATE TABLE assignments(feature_id TEXT PRIMARY KEY,use TEXT NOT NULL,parcel_id TEXT,coverage REAL)")
        it=src.execute("SELECT id,tags,geom FROM features WHERE kind IN ('building','building_part') ORDER BY rowid")
        while rows:=it.fetchmany(3000):
            rows=[(fid,wb) for fid,t,wb in rows if eligible(json.loads(t))]
            if not rows:continue
            counts["eligible_osm"]+=len(rows)
            features=shapely.from_wkb([r[1] for r in rows])
            invalid=~shapely.is_valid(features)
            if invalid.any():features[invalid]=shapely.make_valid(features[invalid])
            area=shapely.area(features)
            fi,pi=tree.query(features,predicate="intersects")
            if not len(fi):continue
            shares=shapely.area(shapely.intersection(features[fi],polygons[pi]))/np.maximum(area[fi],1e-24)
            plausible=(shares>=.72) & (parcel_area[pi]<=5*area[fi])
            subs=np.bincount(fi[shares>.20],minlength=len(rows))
            matches=plausible & (subs[fi]==1)
            output=[]
            for fidx,pidx,share in zip(fi[matches],pi[matches],shares[matches],strict=True):
                fid=rows[fidx][0]; value=labels[pidx]; pid=ids[pidx]
                output.append((fid,value,pid,float(share)));counts[value]+=1
                feature_hash.update(f"{fid}\t{value}\t{pid}\n".encode())
            out.executemany("INSERT INTO assignments VALUES(?,?,?,?)",output)
    stage.replace(db_path)
    receipt=dict(source=URL+".geojson",source_page="https://data.sf.gov/d/c5ge-t6pj",data_as_of=AS_OF,
                 parcel_rows=num,usable_parcels=len(polygons),assignments=sum(v for k,v in counts.items() if k!="eligible_osm"),
                 counts=dict(counts),assignment_sha256=feature_hash.hexdigest(),source_file_sha256=checksums,
                 selection="At least 72% of footprint in one usable parcel; reject another usable parcel overlapping more than 20%; parcel area at most five times footprint. Explicit OSM classes, material, dates and semantic POIs bypass this prior.")
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(num,"parcel rows;",receipt["assignments"],"untyped map features enriched.",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=Path(".cache/san-francisco"))
    prepare(ap.parse_args().cache)
