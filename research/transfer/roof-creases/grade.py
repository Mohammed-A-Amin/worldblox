"""Compare serialized roof elevations to the declared roof planes and two airborne rasters."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox import buildings
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.export import write_json

parser=argparse.ArgumentParser()
parser.add_argument("--candidate",type=Path,default=Path("build/berkeley-roof-creases"))
parser.add_argument("--report",type=Path,default=Path(__file__).with_name("results.json"))
args=parser.parse_args()
base,candidate=Path("build/berkeley-passage-standard-final"),args.candidate
grid=Grid()
source=prepare_survey(grid,Path(".cache/worldblox"),source="global")
observations=prepare_survey(grid,Path(".cache/worldblox"),source="auto")
features={i:(p,t) for i,p,t in load_map(grid,Path(".cache/osm"))[0]}
meta=json.loads((candidate/"manifest.json").read_text())
origin=np.array(meta["assembled_origin_east_up_south_m"])
scenes=[trimesh.load(p/"campus.glb",process=False) for p in (base,candidate)]
report=[]
views=[]
for f in meta["features"]:
    if not any(m.get("roof_profile")=="explicit mapped roof crease" for m in f["pieces"]):
        continue
    poly,tags=features[f["id"]]
    model=buildings.prepare_building(poly,tags,source)
    xy=buildings._lattice(poly.buffer(-.05),.15)
    analytic=buildings._fallback_top(poly,xy,tags,model.wall_ground,model.bottom,model.tag_height)
    # One location per source raster cell; normalize by a common observed ground ring.
    ring=buildings._lattice(poly.buffer(8).difference(poly.buffer(1)),1)
    sites=buildings._lattice(poly.buffer(-.4),1)
    row=dict(feature=f["id"],shape=tags["roof:shape"],analytic_sites=len(xy),variants={})
    for name,scene in zip(("original","explicit"),scenes):
        key=next(n for n in scene.graph.nodes_geometry if "_"+f["id"]+"_" in n and n.endswith("_building"))
        mat,k=scene.graph[key]
        mesh=scene.geometry[k].copy()
        mesh.apply_transform(mat)
        mesh.apply_translation(origin)
        predicted=mesh_heights(mesh,xy)
        raster_prediction=mesh_heights(mesh,sites)-model.wall_ground
        error=np.abs(predicted-analytic)
        scores=dict(triangles=len(mesh.faces),coverage=int(np.isfinite(predicted).sum()),p90_profile_error_m=float(np.nanquantile(error,.9)),max_profile_error_m=float(np.nanmax(error)))
        for year,ground,top in [(2018,observations.reference_ground,observations.reference_surface),(2021,observations.observed_ground,observations.surface)]:
            observed=top(*sites.T)-np.nanmedian(ground(*ring.T))
            ok=np.isfinite(observed)&(observed>1.4)&np.isfinite(raster_prediction)
            distance=raster_prediction[ok]-observed[ok]
            scores[str(year)]=dict(sites=int(ok.sum()),median_abs_m=float(np.median(np.abs(distance))) if ok.any() else None,
                                  shape_median_abs_m=float(np.median(np.abs(distance-np.median(distance)))) if ok.any() else None)
        row["variants"][name]=scores
    report.append(row)
    if tags["roof:shape"]=="gabled":
        c=np.array([poly.centroid.x,analytic.max(),poly.centroid.y])-origin
        views.append(dict(name=f["id"],eye=(c+[8,5,13]).tolist(),target=c.tolist()))
write_json(args.report,report)
write_json(candidate/"cameras.json",views)
print(report)
