"""Round inside corners at multi-arm paved path junctions around shared map nodes."""
from pathlib import Path
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import sys
import runpy
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.strtree import STRtree

from worldblox import mapdata

def additions(grid,features,scenery,src,cache,radius):
    routes={int(f.id[1:]):f for f in scenery.features if f.kind=="road" and
            f.tags.get("highway") in {"footway","pedestrian","path","cycleway"}
            and f.tags.get("layer","0")==f.tags.get("level","0")=="0" and not f.tags.get("tunnel")
            and f.material in {"asphalt","pavers","concrete","brick"} and f.id[1:].isdigit()}
    objects={}
    for url,digest in src["responses_sha256"].items():
        raw=(cache/(sha256(url.encode()).hexdigest()[:24]+".json")).read_bytes()
        assert sha256(raw).hexdigest()==digest
        for o in json.loads(raw)["elements"]:objects[o["type"],o["id"]]=o
    arms=defaultdict(set); incident=defaultdict(set)
    for wid in routes:
        ns=objects["way",wid]["nodes"]
        for a,b in zip(ns,ns[1:]):
            if a==b:continue
            arms[a].add(b);arms[b].add(a)
            incident[a].add(wid);incident[b].add(wid)
    barriers=[p for _,p,_ in features]+[f.geometry for f in scenery.features if f.kind in {"road","area","grove","wall","fence","waterway","steps","bridge"}]
    index=STRtree(barriers)
    new=[]
    for nid,neighbors in arms.items():
        if len(neighbors)<3:continue
        o=objects["node",nid]; pt=Point(grid.project(o["lon"],o["lat"]))
        if not grid.polygon.covers(pt):continue
        ways=[routes[i] for i in sorted(incident[nid])]
        materials={w.material for w in ways}
        if len(materials)!=1:continue
        neighborhood=pt.buffer(radius*1.5).intersection(grid.polygon)
        base=unary_union([w.geometry.intersection(pt.buffer(4*radius)) for w in ways])
        closed=base.buffer(radius,quad_segs=8).buffer(-radius,quad_segs=8)
        delta=closed.intersection(neighborhood).difference(base)
        if delta.area<.1:continue
        ids=index.query(delta,predicate="intersects")
        if len(ids):delta=delta.difference(unary_union([barriers[i] for i in ids]))
        pieces=[g for g in shapely.get_parts(delta) if g.geom_type=="Polygon" and g.area>.10]
        if pieces:new.append((nid,unary_union(pieces),ways[0].material))
    return new

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("radius",type=int,choices=[2,5]);parser.add_argument("--built-ground",action="store_true");parser.add_argument("--join-surface",action="store_true");parser.add_argument("--overlap",type=float,choices=[.02,.05],default=0);args=parser.parse_args()
    original=mapdata.load_map
    def load(grid,cache,**kwargs):
        features,s,src=original(grid,cache,**kwargs)
        added=additions(grid,features,s,src,cache,args.radius)
        if args.built_ground:
            from worldblox.survey import prepare_survey
            survey=prepare_survey(grid,cache.parent/"worldblox",source="global")
            keep=[]
            for nid,p,mat in added:
                parts=[]
                for part in shapely.get_parts(p):
                    xy=np.vstack((np.asarray(part.exterior.coords),np.asarray(part.representative_point().coords)))
                    if np.all(survey.landcover(*xy.T)==50):parts.append(part)
                if parts:keep.append((nid,unary_union(parts),mat))
            added=keep
        for nid,p,mat in added:
            if args.overlap:
                expanded=p.buffer(args.overlap,quad_segs=2)
                route_edges=[s.features[i].geometry for i in s.index.query(expanded,predicate="intersects")
                             if s.features[i].kind=="road" and s.features[i].material==mat]
                p=p.union(expanded.intersection(unary_union(route_edges)))
            s.features.append(mapdata.Feature(f"junction:{nid}","road" if args.join_surface else "area",mat,p,{}))
        src["junction_additions"]={nid:p.area for nid,p,_ in added}
        return features,s,src
    with patch.object(mapdata,"load_map",load):
        sys.argv=["curb_width_build.py","--all-local","--low-relief","build/berkeley-pillar-hydrants",
                  "research/transfer/world-feature-inventory/curb-widths-berkeley.json",f"build/berkeley-junction-r{args.radius}"+("-built" if args.built_ground else "")+("-joined" if args.join_surface else "")+("-overlap5" if args.overlap==.05 else "-overlap" if args.overlap else "")]
        runpy.run_path("research/transfer/world-feature-inventory/curb_width_build.py",run_name="__main__")
