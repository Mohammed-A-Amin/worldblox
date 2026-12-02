"""Grade exported near-ground surfaces and distance to external mapped curb ramp points."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import shape, Point
from shapely.ops import unary_union
import trimesh

from trial import additions
from worldblox.buildings import _lattice
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights
from worldblox.survey import prepare_survey

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--local",action="store_true")
include_local=parser.parse_args().local
base=Path("build/berkeley-bike-stands")
folders=[base]+[Path("build/berkeley-sidewalk-gap"+str(g)) for g in (["0.0","1.5","fitted"]+(["local"] if include_local else []))]
manifest=json.loads((base/"manifest.json").read_bytes())
origin=np.array(manifest["assembled_origin_east_up_south_m"])
grid=Grid(manifest["bounds_wsen"]); features,scenery,_=load_map(grid,Path(".cache/osm"))
bands=[additions(grid,features,scenery,g) for g in ([0.,1.5,json.loads(Path(__file__).with_name("center-offsets.json").read_bytes())["summary"]["fitted_gap_m"]]+(["local"] if include_local else []))]
domain=unary_union([p.buffer(.3) for band in bands[:3] for _,_,p,_,_ in band])
xy=np.unique(np.concatenate([_lattice(p,.5) for p in shapely.get_parts(domain) if p.area>.1]),axis=0)
pts=shapely.points(xy)
def ref(layer):
    fs=json.loads(Path(f".cache/campus-surface-audit/berkeley-{layer}.geojson").read_bytes())
    geom=unary_union([shapely.make_valid(shapely.transform(shape(f["geometry"]),grid.project,interleaved=False)) for f in fs])
    return shapely.covers(geom,pts)
streets,greens=ref(38),ref(12)
route_ids={fid for fid,*_ in bands[0]}
near=unary_union([f.centerline.buffer(15) for f in scenery.features if f.id in route_ids])
source=Path(".cache/campus-surface-audit/berkeley-city-ramps.geojson")
ramps=[]
for f in json.loads(source.read_bytes())["features"]:
    if f["properties"]["RAMP_TYPE"] not in {"MID","APEX","PERPENDICULAR"}:continue
    p=Point(grid.project(*f["geometry"]["coordinates"][:2]))
    if near.covers(p):ramps.append(p)
existing=unary_union([f.geometry for f in scenery.features if f.kind=="road" and f.tags.get("highway") in {"footway","pedestrian"} and f.tags.get("level","0")==f.tags.get("layer","0")=="0"])
summary={"ramp_source_sha256":sha256(source.read_bytes()).hexdigest(),"ramps_within_15m":len(ramps),"variants":{}}
for i,folder in enumerate(folders):
    scene=trimesh.load(folder/"campus.glb",process=False)
    ground=np.full(len(xy),np.nan);top=ground.copy()
    for n in scene.graph.nodes_geometry:
        land=n.endswith("_ground")
        if not land and not any("_"+m+"_" in n for m in ("concrete","asphalt","pavers","brick")):continue
        t,k=scene.graph[n];mesh=scene.geometry[k].copy();mesh.apply_transform(t);mesh.apply_translation(origin)
        lo,hi=mesh.bounds[:,[0,2]]
        ix=((xy>=lo)&(xy<=hi)).all(axis=1)
        if ix.any():
            h=ground if land else top
            h[ix]=np.fmax(h[ix],mesh_heights(mesh,xy[ix]))
    paved=(top-ground>=-.005)&(top-ground<.22)
    if i==0:baseline=paved.copy()
    delta=paved&~baseline
    walks=existing if i==0 else unary_union([existing]+[p for _,_,p,_,_ in bands[i-1]])
    distances=[walks.distance(p) for p in ramps]
    summary["variants"][folder.name]=dict(samples=len(xy),reference_street=int(streets.sum()),paved_street=int((streets&paved).sum()),
        added=int(delta.sum()),added_street=int((delta&streets).sum()),added_landscape=int((delta&greens).sum()),
        added_neither=int((delta&~greens&~streets).sum()),lost=int((baseline&~paved).sum()),
        ramps_within_1m=sum(d<=1 for d in distances),median_ramp_distance_m=float(np.median(distances)),ramp_distances_m=distances)
Path(__file__).with_name("local-mesh-results.json" if include_local else "results.json").write_text(json.dumps(summary,indent=2)+"\n")
survey=prepare_survey(grid,Path(".cache/worldblox"),source="global")
fid,side,p,_,_=max(bands[0],key=lambda r:r[2].area)
road=next(f for f in scenery.features if f.id==fid);target=np.array(p.representative_point().coords[0])
line=road.centerline; station=line.project(Point(target))
eye=np.array(line.interpolate(station+8 if station+8<line.length else max(0,station-8)).coords[0])
cam=dict(name=fid+"-"+side,eye=([eye[0],float(survey.ground(*eye))+1.65,eye[1]]-origin).tolist(),
         target=([target[0],float(survey.ground(*target))+.4,target[1]]-origin).tolist())
for folder in folders[1:4]:(folder/"cameras.json").write_text(json.dumps([cam]))
print({k:{q:v for q,v in r.items() if q!="ramp_distances_m"} for k,r in summary["variants"].items()})
