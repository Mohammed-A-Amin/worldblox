"""Recover exterior doors on hills where a mapped numbered floor meets an outdoor path."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh

from door_readback import depths
from sill_grade import PAVING
from worldblox.campus_building_grade import _world_mesh
from worldblox.entrances import index_entrances
from worldblox.grid import Grid
from worldblox.mapdata import load_map
sys.path.append(str(Path(__file__).resolve().parent.parent/"junction-elevations"))
from discover import extract,read_heights


def run(base,older_dataset=None):
    m=json.loads((base/"manifest.json").read_bytes());grid=Grid(m["bounds_wsen"])
    cache=Path(".cache/osm")
    buildings,_,sources=load_map(grid,cache)
    objs={}
    package_sources=json.loads((base/"sources.json").read_bytes())
    assert sources["responses_sha256"]==package_sources["map"]["responses_sha256"]
    primary_dataset=package_sources["survey"].get("surface",{}).get("dataset")
    for url,checksum in sources["responses_sha256"].items():
        raw=(cache/(sha256(url.encode()).hexdigest()[:24]+".json")).read_bytes()
        assert sha256(raw).hexdigest()==checksum
        for e in json.loads(raw)["elements"]:objs[e["type"],e["id"]]=e
    ways={i:v for (k,i),v in objs.items() if k=="way"}
    relations=[v for (k,i),v in objs.items() if k=="relation"]
    approaches=defaultdict(list)
    for wid,way in ways.items():
        t=way.get("tags",{})
        if t.get("highway") not in ("footway","pedestrian","path","steps") or any(t.get(k,"no")!="no" for k in ("indoor","tunnel","area")):continue
        for a,b in (way["nodes"][:2],way["nodes"][-1:-3:-1]):approaches[a].append((wid,b))
    def xy(n):
        point=objs["node",n]
        return np.array(grid.project(point["lon"],point["lat"]))
    nodes=[];rows={}
    for (kind,n),obj in objs.items():
        tags=obj.get("tags",{})
        if kind!="node" or not tags.get("entrance") or not tags.get("level","").isdigit() or int(tags["level"])<1:continue
        if not grid.polygon.covers(shapely.Point(xy(n))):continue
        row=rows[n]=dict(level=tags["level"],door=tags.get("door"),status="no explicit door and exterior approach")
        if tags.get("door") not in ("yes","hinged","double","swinging") or not approaches[n]:continue
        # The topology and physical surface checks below replace the default ground-floor filter.
        nodes.append(dict(obj,tags={k:v for k,v in tags.items() if k!="level"}))
        row["status"]="no unambiguous exterior host"
    owners,_=index_entrances(nodes,{v["id"]:xy(v["id"]) for v in nodes},buildings,ways,relations,grid.polygon)
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    for fid,doors in owners.items():
        hosts=[k for k in scene.graph.nodes_geometry if "_"+fid+"_" in k and k.endswith("_building")]
        if len(hosts)!=1:continue
        shell=_world_mesh(scene,hosts,m["assembled_origin_east_up_south_m"])
        for d in doors:
            row=rows[d.node];row.update(building=fid,host=hosts[0],origin=d.origin.tolist(),normal=d.normal.tolist(),axis=d.axis.tolist(),width_m=d.width,height_m=d.height)
            candidates=[]
            for wid,b in approaches[d.node]:
                vec=xy(b)-d.origin;length=np.linalg.norm(vec)
                if length<1 or vec@d.normal/length<.40:continue
                q=d.origin+np.outer([.15,.45,.75,1.],vec/length)
                y=read_heights(base,q,PAVING)
                if np.isfinite(y).all() and np.ptp(y)<.24:candidates.append((wid,q,y))
            row["status"]="missing or ambiguous continuous exterior pavement"
            if len(candidates)!=1:continue
            wid,q,y=candidates[0]
            grade=float(y[0]);row.update(way=wid,paving_m=y.tolist(),grade=grade)
            # Use actual shell face elevations at leaf and jamb locations.
            xz=d.origin+np.outer([-.5,0,.5],d.width*d.axis)+2*d.normal
            probe=np.vstack([np.c_[xz[:,0],np.full(3,grade+h),xz[:,1]] for h in (.2,1.,d.height+.07)])
            hits=depths(shell,probe,d.normal)
            row["status"]="no continuous wall at mapped position"
            if not np.isfinite(hits).all() or np.max(abs(hits))>.10:continue
            row["status"]="unresolved surveyed approach"
            if primary_dataset is None:
                row["status"]="no classified ground survey"
                continue
            for flight,dataset in (("primary",primary_dataset),("older",older_dataset)):
                if dataset is None:continue
                pts=extract(grid,shapely.LineString(q).buffer(.65),dataset,classes=(2,))
                close=pts[abs(pts[:,2]-grade)<.40]
                row[flight]=dict(dataset=dataset,ground_returns=len(pts),near_grade=len(close),median_ground_m=float(np.median(pts[:,2])) if len(pts) else None)
            primary=row["primary"]
            if primary["near_grade"]>=3 and abs(primary["median_ground_m"]-grade)<.20:row["status"]="eligible"
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","output"):p.add_argument(k,type=Path)
    p.add_argument("--older-dataset",help="Optional independent local EPT survey for readback")
    a=p.parse_args();result=run(a.base,a.older_dataset);a.output.write_text(json.dumps(result,indent=2)+'\n')
