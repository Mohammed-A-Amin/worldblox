"""Fit a city-balanced effective height per mapped floor and build the held-out city."""
import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import box, shape

from worldblox.build import compile_region, load_policy
from worldblox.buildings import _meters, _roof_rise
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

HERE=Path(__file__).parent
sources=json.loads((HERE.parent/"global-height-prior/regions.json").read_text())
def group(n):
    return "1" if n==1 else "2-3" if n<=3 else "4-7" if n<=7 else "8+"

def observations():
    rows=[]
    for city,bounds in sources["train"].items():
        region=box(*bounds)
        records=json.loads((Path("build/global-height-prior/data")/(city+".geojson")).read_text())
        for f in records["features"]:
            p=f["properties"]
            n,h=p.get("num_floors"),p.get("height")
            if (not n or not h or n<1 or n>60 or not 2<=h<=200 or p.get("has_parts")
                or p.get("is_underground") or p.get("min_height") or p.get("roof_height") or p.get("num_floors_underground")
                or {s["dataset"] for s in p["sources"]}!={"OpenStreetMap"} or not region.covers(shape(f["geometry"]))):
                continue
            rows.append((city,group(n),n,h))
    return rows

def fit(rows):
    rates={}
    for category in ("1","2-3","4-7","8+"):
        city_medians=[]
        for city in sorted({r[0] for r in rows}):
            ratios=[h/n for c,g,n,h in rows if c==city and g==category]
            if len(ratios)>=5:
                city_medians.append(float(np.median(ratios)))
        rates[category]=float(np.median(city_medians)) if len(city_medians)>=2 else 3.2
    return rates

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city",choices=["berkeley","oakland"])
    parser.add_argument("variant",choices=["baseline","learned"])
    args=parser.parse_args()
    name="berkeley-open-shelters" if args.city=="berkeley" else "oakland-roof-height-half"
    grid=Grid(json.loads((Path("build")/name/"manifest.json").read_text())["bounds_wsen"])
    rows=observations()
    rates=fit(rows)
    validation={}
    for city in sources["train"]:
        test=[r for r in rows if r[0]==city]
        coeff=fit([r for r in rows if r[0]!=city])
        if test:
            errors=[[abs(n*3.2-h),abs(n*coeff[g]-h)] for _,g,n,h in test]
            validation[city]=dict(rows=len(test),median_m=np.median(errors,axis=0).tolist())
    features,scenery,src=load_map(grid,Path(".cache/osm"),building_passages=True)
    inputs=[]; matched={}
    for fid,p,t in features:
        n=_meters(t.get("building:levels"))
        if (n and n.is_integer() and 1<=n<=60 and grid.polygon.covers(p) and
                not any(k in t for k in ("height","building:part","min_height","building:min_level","roof:levels","roof:height","roof:shape"))):
            h=n*rates[group(n)]
            matched[fid]=dict(levels=n,rate=rates[group(n)],height=h)
            if args.variant=="learned":
                t=t|{"height":str(h)}
        inputs.append((fid,p,t))
    src["storey_height_trial"]=dict(rates=rates,training_rows=len(rows),withheld_city=validation,matches=matched,variant=args.variant)
    survey=prepare_survey(grid,Path(".cache/worldblox"),source="global")
    out=Path("build")/(args.city+"-storey-"+args.variant)
    if out.exists():
        raise FileExistsError(out)
    compile_region(grid,survey,inputs,scenery,src,out,load_policy(None,grid,survey),registered_facades=False)
if __name__=="__main__":
    main()
