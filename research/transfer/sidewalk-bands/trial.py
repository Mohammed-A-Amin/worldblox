"""Infer an explicit sided sidewalk from its parent road when the walk is not mapped separately."""
from pathlib import Path
import argparse
import json
import runpy
import sys
from unittest.mock import patch

import shapely
from shapely.ops import unary_union
from shapely.strtree import STRtree
from worldblox import mapdata
from worldblox.mapdata import Feature, _measure, SURFACE

def side_enabled(tags,side):
    value=tags.get("sidewalk:"+side,tags.get("sidewalk:both"))
    if value is not None:return value=="yes"
    return tags.get("sidewalk") in ("both",side)

def additions(grid,features,scenery,gap):
    if gap=="local":
        from calibrate import sample_grid
        from local import anchors,descriptor,predict
        donors=anchors(scenery.features,sample_grid(grid,scenery))
    obstacles=[p for _,p,_ in features]+[f.geometry for f in scenery.features
        if f.kind in {"road","area","grove","wall","fence","steps","waterway","bridge"}]
    index=STRtree(obstacles)
    made=[]
    for road in scenery.features:
        t=road.tags
        if (road.kind!="road" or t.get("highway") not in {"residential","unclassified","tertiary","secondary","primary","service","living_street"}
                or t.get("layer","0")!="0" or t.get("level","0")!="0" or t.get("bridge","no")!="no" or t.get("tunnel","no")!="no"):continue
        line=road.centerline
        if line is None or not line.length:continue
        half=road.geometry.area/(2*line.length)
        for side,sign in (("left",-1),("right",1)):
            if not side_enabled(t,side):continue
            width=_measure(t.get(f"sidewalk:{side}:width",t.get("sidewalk:both:width",t.get("sidewalk:width"))),1.8)
            if not .5<=width<=8:continue
            material=SURFACE.get(t.get(f"sidewalk:{side}:surface",t.get("sidewalk:both:surface",t.get("sidewalk:surface"))),"concrete")
            # In east/south coordinates the positive GEOS side is geographic right.
            offset=predict(descriptor(road,side),donors,"street")[0] if gap=="local" else gap
            inner=sign*(half+offset)
            outer=line.buffer(inner+sign*width,single_sided=True)
            band=outer.difference(line.buffer(inner,single_sided=True)).intersection(grid.polygon)
            ids=index.query(band,predicate="intersects")
            if len(ids):band=band.difference(unary_union([obstacles[i] for i in ids]))
            pieces=[p for p in shapely.get_parts(band) if p.geom_type=="Polygon" and p.area>.15]
            if pieces:made.append((road.id,side,unary_union(pieces),material,width))
    return made

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("city",choices=["berkeley","cambridge"])
    parser.add_argument("gap",choices=["0.0","1.5","fitted","local"]);args=parser.parse_args()
    gap=json.loads(Path(__file__).with_name("center-offsets.json").read_bytes())["summary"]["fitted_gap_m"] if args.gap=="fitted" else "local" if args.gap=="local" else float(args.gap)
    original=mapdata.load_map
    def load(grid,cache,**kwargs):
        features,s,src=original(grid,cache,**kwargs)
        made=additions(grid,features,s,gap)
        for fid,side,p,material,w in made:
            s.features.append(Feature(f"{fid}:sidewalk:{side}","area",material,p,{}))
        s.index=STRtree([f.geometry.buffer(8) if f.kind in mapdata.POINT_PROPS else f.geometry for f in s.features])
        src["sidewalk_bands"]=[dict(way=f,side=side,material=m,width_m=w,area_m2=p.area) for f,side,p,m,w in made]
        return features,s,src
    dest=Path("build")/(args.city+"-sidewalk-gap"+str(args.gap))
    with patch.object(mapdata,"load_map",load):
        if args.city=="berkeley":
            sys.argv=["curb_width_build.py","--all-local","--low-relief","build/berkeley-pillar-hydrants",
                      "research/transfer/world-feature-inventory/curb-widths-berkeley.json",str(dest)]
            runpy.run_path("research/transfer/world-feature-inventory/curb_width_build.py",run_name="__main__")
        else:
            from worldblox import build
            sys.argv=["build","--bounds","0.1145","52.2033","0.1199","52.2075","--output",str(dest)]
            with patch.object(build,"load_map",load):build.main()
