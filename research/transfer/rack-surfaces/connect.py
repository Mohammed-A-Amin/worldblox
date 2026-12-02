"""Bridge short gaps between mapped stand rows and one neighboring ground-level paved route."""
from pathlib import Path
import sys
import runpy
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree

import trial as pads
from worldblox import mapdata

def connect(grid,features,scenery,require_footway,all_routes=False):
    roads=[f for f in scenery.features if f.kind=="road" and f.material in {"asphalt","concrete","pavers","brick"}
           and f.tags.get("highway") in ({"footway","pedestrian"} if require_footway else {"footway","pedestrian","service"})
           and f.tags.get("layer","0")==f.tags.get("level","0")=="0"]
    index=STRtree([f.geometry for f in roads])
    barriers=[p for _,p,_ in features]+[f.geometry for f in scenery.features if f.kind in {"grove","area","steps","waterway","wall","fence","bridge"}]
    blocked=STRtree(barriers)
    results=[]
    for stand in scenery.features:
        if stand.kind!="bike_stands":continue
        row=stand.centerline
        nearby=index.query(row.buffer(10))
        if not len(nearby):continue
        routes=sorted((roads[i] for i in nearby),key=lambda f:(f.geometry.distance(row),f.id))
        for road in routes if all_routes else routes[:1]:
            # Use stations across the whole row, even when the tile boundary cuts across it.
            sites=[row.interpolate(t,normalized=True) for t in np.linspace(0,1,max(3,int(np.ceil(row.length))+1))]
            edge=[nearest_points(pt,road.geometry)[1] for pt in sites]
            strips=[]
            for a,b,c,d in zip(sites,sites[1:],edge[1:],edge):
                if max(a.distance(d),b.distance(c))>10:continue
                p=shapely.make_valid(Polygon([a,b,c,d]))
                if p.area<.02 or len(blocked.query(p,predicate="intersects")):continue
                strips.extend(g for g in shapely.get_parts(p) if g.geom_type=="Polygon")
            if not strips:continue
            patch=unary_union(strips).intersection(grid.polygon)
            occupied=index.query(patch,predicate="intersects")
            patch=patch.difference(unary_union([roads[i].geometry for i in occupied]))
            if patch.area>0.1:results.append((stand.id,road.id,patch))
    return results

if __name__=="__main__":
    footway="--footway" in sys.argv
    all_routes="--all-routes" in sys.argv
    city="cambridge" if "--cambridge" in sys.argv else "berkeley"
    dest=Path("build")/(city+"-rack-connect-"+("all" if all_routes else "footway" if footway else "nearest"))
    original=mapdata.load_map
    def load(grid,cache,**kwargs):
        feats,s,source=original(grid,cache,**kwargs)
        rendered={f.id for f in s.features if f.kind=="bike_stands"}
        base=[(fid,p) for fid,p,_ in pads.candidates(grid,cache,feats,s,source) if fid in rendered]
        connectors=connect(grid,feats,s,footway,all_routes)
        for fid,p in base:
            s.features.append(mapdata.Feature(fid+":pad","area","concrete",p,{}))
        for fid,rid,p in connectors:
            s.features.append(mapdata.Feature(fid+":connection:"+rid,"area","concrete",p,{}))
        s.index=STRtree([f.geometry.buffer(8) if f.kind in mapdata.POINT_PROPS else f.geometry for f in s.features])
        source["rack_connectors"]=[dict(row=fid,route=rid,area_m2=p.area) for fid,rid,p in connectors]
        return feats,s,source
    with patch.object(mapdata,"load_map",load):
        if city=="berkeley":
            sys.argv=["curb_width_build.py","--all-local","--low-relief","build/berkeley-pillar-hydrants",
                      "research/transfer/world-feature-inventory/curb-widths-berkeley.json",str(dest)]
            runpy.run_path("research/transfer/world-feature-inventory/curb_width_build.py",run_name="__main__")
        else:
            from worldblox import build
            sys.argv=["build","--bounds","0.1145","52.2033","0.1199","52.2075","--output",str(dest)]
            with patch.object(build,"load_map",load):build.main()
