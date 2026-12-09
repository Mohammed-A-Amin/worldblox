"""Run Rohit's native city-profile compiler on each selected San Francisco district."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

import shapely
from shapely import box
from shapely.geometry import shape

from city_evidence import FRAME, ROOT
from district_sources import DEFAULT_CACHE, SOURCE, prime_district
from district_store import district_record
from worldblox.grid import Grid

HERE=Path(__file__).resolve().parent
RUNNER=ROOT/"research/berkeley/accuracy-pilot/rebuild_campus.py"
PROFILE=ROOT/"worldblox/data/cities/san-francisco.json"
SPAN=640


def write_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False) as f:
        json.dump(data,f,indent=2);f.write("\n")
        staging=Path(f.name)
    staging.replace(path)


def district_cells(geom):
    if geom.is_empty:
        return
    west,north,east,south=geom.bounds
    for row in range(math.floor(north/SPAN),math.floor(south/SPAN)+1):
        for col in range(math.floor(west/SPAN),math.floor(east/SPAN)+1):
            if geom.intersects(box(col*SPAN,row*SPAN,(col+1)*SPAN,(row+1)*SPAN)):
                yield col,row


def selection(source):
    geojson=json.loads((source/"land.geojson").read_bytes())
    land=shapely.transform(shape(geojson["geometry"]),FRAME.project,interleaved=False)
    cells={index for poly in land.geoms for index in district_cells(poly)}
    # Include mapped roads, bridges, buildings and piers in the county's waters.
    db=sqlite3.connect(f"file:{source}/features.sqlite?mode=ro",uri=True)
    for blob, in db.execute("SELECT geom FROM features WHERE kind IN ('road','rail','building','building_part','structure')"):
        g=shapely.from_wkb(blob); xmin,ymin,xmax,ymax=g.bounds
        x0,z0=FRAME.project(xmin,ymax); x1,z1=FRAME.project(xmax,ymin)
        idx=math.floor(x0/SPAN),math.floor(z0/SPAN)
        if idx in cells and idx==(math.floor(x1/SPAN),math.floor(z1/SPAN)):
            continue
        cells.update(district_cells(shapely.transform(g,FRAME.project,interleaved=False)))
    db.close()
    districts=[]
    north_beach=FRAME.project(-122.4103,37.8006)
    for col,row in sorted(cells):
        x,z=col*SPAN,row*SPAN
        w,n=FRAME.lonlat(x,z); e,s=FRAME.lonlat(x+SPAN,z+SPAN)
        polygon=box(x,z,x+SPAN,z+SPAN)
        districts.append({"id":f"x{col}_z{row}", "bounds_wsen":[float(w),float(s),float(e),float(n)],
            "land_components":[i for i,p in enumerate(land.geoms) if p.intersection(polygon).area>0],
            "distance_to_north_beach_m":round(math.hypot(north_beach[0]-x-SPAN/2,north_beach[1]-z-SPAN/2))})
    # Emit the dense central city, some outlying districts, and vacant coast early.
    return sorted(districts,key=lambda d:d["distance_to_north_beach_m"])


def build_one(item,out,cache,source,profile):
    name=item["id"]; dest=out/"districts"/name
    if (dest/"district.json").exists():
        return json.loads((dest/"district.json").read_bytes())
    archive=dest/"place.rbxlx.zst"
    start=time.monotonic()
    scratch=Path(tempfile.mkdtemp(dir=out/"working",prefix=name+"-"))
    prime=prime_district(Grid(item["bounds_wsen"]),cache,source)
    args=[sys.executable,str(RUNNER),str(scratch),"--cache",str(cache),"--city-profile",str(profile),
          "--bounds",*map(str,item["bounds_wsen"]),"--streetscape","--generation-only"]
    log=out/"logs"/(name+".log")
    env=dict(os.environ,PYTHONHASHSEED="0",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    with log.open("w") as f:
        subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,env=env,check=True)
    receipt=json.loads((scratch/"Generation evidence.json").read_bytes())
    mesh_manifest=json.loads((scratch/"Rebuilt/geometry/manifest.json").read_bytes())
    record=district_record(scratch,archive,FRAME.bounds)
    if record["unsupported_facade_modules"]:
        raise ValueError(f"Unsupported facade modules in {name}")
    dest.mkdir(parents=True,exist_ok=True)
    for src,dst in [(scratch/"Generation evidence.json","Generation evidence.json"),
                    (scratch/"Rebuilt/geometry/sources.json","sources.json"),(scratch/"cameras.json","cameras.json")]:
        shutil.copyfile(src,dest/dst)
    write_json(dest/"building-ids.json",[f["id"] for f in mesh_manifest["features"]])
    record.update(id=name,archive=str(archive.relative_to(out)),land_components=item["land_components"],
                  openings=receipt["recessed_facades"]["openings"],shape_triangles=receipt["tile_checks"]["triangles"],
                  height_source="global survey and mapped building heights",source=prime,elapsed_s=round(time.monotonic()-start,2))
    write_json(dest/"district.json",record)
    shutil.rmtree(scratch)
    return record


def run(args):
    out=args.output.resolve();source=args.source.resolve();cache=args.cache.resolve();profile=args.profile.resolve()
    for directory in ("working","logs","districts"): (out/directory).mkdir(exist_ok=True,parents=True)
    plan_file=out/"selection.json"
    if plan_file.is_file():
        records=json.loads(plan_file.read_bytes())["districts"]
    else:
        records=selection(source)
        write_json(plan_file,{"frame_bounds_wsen":FRAME.bounds,"district_span_m":SPAN,
            "city_profile_sha256":hashlib.sha256(profile.read_bytes()).hexdigest(),"districts":records})
    if hashlib.sha256(profile.read_bytes()).hexdigest()!=json.loads(plan_file.read_bytes())["city_profile_sha256"]:
        raise ValueError("The recorded selection belongs to a different facade profile; choose a fresh output directory")
    if args.plan_only:
        print(f"{len(records)} districts selected",flush=True);return
    chosen=[r for r in records if not args.only or r["id"] in args.only]
    if args.only and len(chosen)!=len(set(args.only)):
        raise ValueError("Unknown district ID; inspect selection.json")
    print(f"Starting {len(chosen)} districts with {args.workers} compiler workers",flush=True)
    tracked=[RUNNER,RUNNER.with_name("build_pilot.py"),RUNNER.with_name("city_profile.py"),
             ROOT/"worldblox/build.py",ROOT/"worldblox/global_survey.py",ROOT/"worldblox/mapdata.py",
             ROOT/"worldblox/roof_composition.py",ROOT/"worldblox/studio_preview.py",
             HERE/"district_sources.py",HERE/"district_store.py",Path(__file__).resolve()]
    recipe={"base_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
        "native_baseline":"f561562","compiler_entrypoint":str(RUNNER.relative_to(ROOT)),
        "flags":["--city-profile",str(profile.relative_to(ROOT)),"--bounds","W","S","E","N","--streetscape","--generation-only"],
        "code_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked},
        "photo_library_sha256":hashlib.sha256(profile.read_bytes()).hexdigest(),"python":sys.version}
    recipe_file=out/"recipe.json"
    if not recipe_file.exists():
        write_json(recipe_file,recipe)
    elif json.loads(recipe_file.read_bytes())!=recipe:
        version=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()[:16]
        write_json(out/"replay-recipes"/f"{version}.json",recipe)
    errors={}
    with ThreadPoolExecutor(args.workers) as pool:
        futures={pool.submit(build_one,r,out,cache,source,profile):r for r in chosen}
        for n,f in enumerate(as_completed(futures),1):
            r=futures[f]
            try:
                state=f.result()
                print(f"{n}/{len(chosen)} {r['id']} {state['tiles']} tiles, {state['facade_modules']} modules",flush=True)
            except Exception as exc:
                errors[r["id"]]=f"{type(exc).__name__}: {exc}"
                print(f"ERROR {r['id']} {errors[r['id']]}",flush=True)
    done=[json.loads((out/"districts"/r["id"]/"district.json").read_bytes()) for r in records
          if (out/"districts"/r["id"]/"district.json").exists()]
    recovered=sorted({r["id"] for r in done} & errors.keys())
    for district in recovered:
        errors.pop(district)
    write_json(out/"index.json",{"frame_bounds_wsen":FRAME.bounds,"district_span_m":SPAN,
        "method":"Rohit native city profile, streetscape, selected by county land and mapped infrastructure",
        "selection_count":len(records),"completed":len(done),"failure_count":len(errors),
        "errors":errors,"recovered_during_run":recovered,"districts":done})
    if errors:raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--cache",type=Path,default=DEFAULT_CACHE)
    parser.add_argument("--profile",type=Path,default=PROFILE)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--only",nargs="+")
    run(parser.parse_args())
