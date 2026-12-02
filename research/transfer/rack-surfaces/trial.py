"""Try a supporting surface under mapped stand areas or a narrow strip along mapped stand rows."""
from pathlib import Path
from hashlib import sha256
import json
import runpy
import sys
from unittest.mock import patch

import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from worldblox import mapdata

def candidates(grid,cache,features,scenery,source):
    objects={}
    for url,digest in source["responses_sha256"].items():
        raw=(Path(cache)/(sha256(url.encode()).hexdigest()[:24]+".json")).read_bytes()
        assert sha256(raw).hexdigest()==digest
        for e in json.loads(raw)["elements"]:
            objects[e["type"],e["id"]]=e
    protected=[p for _,p,_ in features]+[f.geometry for f in scenery.features if f.kind in ("grove","area","road","steps","bridge","waterway")]
    index=STRtree(protected)
    result=[]
    for (kind,ident),way in objects.items():
        t=way.get("tags",{})
        if (kind!="way" or t.get("amenity")!="bicycle_parking" or t.get("bicycle_parking")!="stands"
                or not mapdata._outdoor(t) or any(t.get(k,"0")!="0" for k in ("level","layer","level:ref"))
                or t.get("building") or t.get("surface") in {"grass","ground","dirt"}):
            continue
        nodes=[objects.get(("node",n)) for n in way["nodes"]]
        if not all(nodes):continue
        coords=[grid.project(n["lon"],n["lat"]) for n in nodes]
        line=LineString(coords)
        poly=Polygon(coords) if line.is_ring else line.buffer(.55,cap_style="flat")
        if not poly.is_valid:continue
        poly=poly.intersection(grid.polygon)
        ids=index.query(poly,predicate="intersects")
        if len(ids):poly=poly.difference(unary_union([protected[i] for i in ids]))
        if poly.area>=1:
            result.append((f"w{ident}",poly,"mapped_area" if line.is_ring else "estimated_strip"))
    return result

if __name__=="__main__":
    stands_only="--stands-only" in sys.argv[1:]
    original=mapdata.load_map
    def load(grid,cache,**kwargs):
        feats,s,src=original(grid,cache,**kwargs)
        pads=candidates(grid,cache,feats,s,src)
        if stands_only:
            rendered={f.id for f in s.features if f.kind=="bike_stands"}
            pads=[record for record in pads if record[0] in rendered]
        for fid,p,boundary in pads:
            s.features.append(mapdata.Feature(fid+":pad","area","concrete",p,{}))
        # The P46 runner rebuilds the spatial index after adjusting road widths.
        src["estimated_rack_surfaces"]={fid:dict(boundary=b,area_m2=p.area) for fid,p,b in pads}
        return feats,s,src
    sys.argv=["curb_width_build.py","--all-local","--low-relief","build/berkeley-pillar-hydrants",
              "research/transfer/world-feature-inventory/curb-widths-berkeley.json","build/berkeley-rack-surfaces"+("-gated" if stands_only else "")]
    with patch.object(mapdata,"load_map",load):
        runpy.run_path("research/transfer/world-feature-inventory/curb_width_build.py",run_name="__main__")
