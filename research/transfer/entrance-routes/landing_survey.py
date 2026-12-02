"""Compare cross-flight height differences against an evaluation-only LiDAR flight."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import HALO, RESOLUTION, prepare_survey

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("exports",type=Path,nargs="+")
parser.add_argument("--longitudinal", action="store_true")
parser.add_argument("--count-test", action="store_true")
parser.add_argument("--new-flight", action="store_true")
parser.add_argument("--unseen-ways", action="store_true")
parser.add_argument("--output",type=Path)
args = parser.parse_args()
excluded = set()
if args.unseen_ways:
    prior = json.loads(Path(__file__).with_name("count-original-flight.json").read_bytes())
    excluded = set(next(iter(prior["trials"].values()))["tagged"]["ways"])
manifest = json.loads((args.exports[0]/"manifest.json").read_bytes())
grid = Grid(manifest["bounds_wsen"])
survey = prepare_survey(grid, Path(".cache/worldblox"), source="alameda")
_,scene,_ = load_map(grid,Path(".cache/osm"),building_passages=True)
xy, materials, ways, count_predictions = [], [], [], []
for feature in scene.features:
    line = feature.centerline
    if feature.id in excluded or feature.kind != "steps" or line.length < 2 or not grid.polygon.covers(feature.geometry):
        continue
    if args.longitudinal:
        inset = line.length/4 if args.unseen_ways else .45
        xy.extend([line.interpolate(at).coords[0] for at in (inset,line.length-inset)])
        materials.extend((feature.material,feature.material))
        ways.append(feature.id)
        count = feature.tags.get("step_count","")
        direction = {"up":1,"down":-1}.get(feature.tags.get("incline"))
        count_predictions.append(direction*(int(count)-1)*(1-2*inset/line.length)
                                 if direction and count.isdecimal() and int(count)>1 else np.nan)
        continue
    width = feature.geometry.area/line.length
    if .7*width < 1.0:
        continue
    for station in (.45,line.length-.45):
        point = np.asarray(line.interpolate(station).coords[0])
        tangent = np.subtract(line.interpolate(station+.1).coords[0],line.interpolate(station-.1).coords[0])
        if np.linalg.norm(tangent)<1e-6:
            continue
        normal = tangent[::-1]*[-1,1]/np.linalg.norm(tangent)
        xy.extend((point-.35*width*normal, point+.35*width*normal))
        materials.extend((feature.material,feature.material))
        ways.append(feature.id)
xy = np.asarray(xy)
materials = np.asarray(materials)
surface = survey.reference_surface(*xy.T)
ground = survey.reference_ground(*xy.T)
exposed = (np.isfinite(surface+ground) & (np.abs(surface-ground) <= .30)).reshape(-1,2).all(axis=1)
cells = np.floor((xy+HALO)/RESOLUTION).astype(int).reshape(-1,2,2)
exposed &= (cells[:,0]!=cells[:,1]).any(axis=1)
if args.new_flight:
    earlier = exposed.copy()
    surface = survey.surface(*xy.T)
    ground = survey.observed_ground(*xy.T)
    exposed = (np.isfinite(surface+ground) & (np.abs(surface-ground)<=.30)).reshape(-1,2).all(axis=1)
    exposed &= (cells[:,0]!=cells[:,1]).any(axis=1)
    exposed &= ~earlier
target = np.diff(surface.reshape(-1,2),axis=1).ravel()
result = dict(eligible_pairs=len(exposed),observed_pairs=int(exposed.sum()),
              observed_ways=len(set(np.asarray(ways)[exposed])), source=survey.provenance["primary_lidar" if args.new_flight else "evaluation_only_lidar"]["dataset"], trials={})
for folder in args.exports:
    meta = json.loads((folder/"manifest.json").read_bytes())
    assert meta["bounds_wsen"] == manifest["bounds_wsen"]
    glb = trimesh.load(folder/"campus.glb",process=False)
    top = np.full(len(xy),np.nan)
    for node in glb.graph.nodes_geometry:
        material = node.rsplit("_",2)[-2]
        if material not in materials:
            continue
        transform,key = glb.graph[node]
        mesh = glb.geometry[key].copy()
        mesh.apply_transform(transform)
        mesh.apply_translation(meta["assembled_origin_east_up_south_m"])
        lo,hi = mesh.bounds[:,[0,2]]
        hit = (materials==material) & ((xy>=lo)&(xy<=hi)).all(axis=1)
        if hit.any():
            top[hit] = np.fmax(top[hit],mesh_heights(mesh,xy[hit]))
    delta = np.diff(top.reshape(-1,2),axis=1).ravel()
    valid = exposed & np.isfinite(delta)
    err = np.abs(delta[valid]-target[valid])
    result["trials"][folder.name] = dict(samples=int(valid.sum()),median_m=float(np.median(err)),p90_m=float(np.quantile(err,.9)),mean_m=float(np.mean(err)))
    if args.count_test:
        selected = valid & np.isfinite(count_predictions)
        errors = np.abs(delta[selected]-target[selected])
        result["trials"][folder.name]["tagged"] = dict(samples=len(errors),mean_m=float(errors.mean()) if len(errors) else None,median_m=float(np.median(errors)) if len(errors) else None,p90_m=float(np.quantile(errors,.9)) if len(errors) else None,
            ways={fid:dict(observed_m=float(ref),mesh_m=float(actual)) for fid,ref,actual in zip(np.asarray(ways)[selected],target[selected],delta[selected])})
if args.longitudinal:
    count_predictions = np.asarray(count_predictions)
    subset = valid & np.isfinite(count_predictions)
    if subset.any():
        result["tagged_rise_screen"] = dict(samples=int(subset.sum()),
             last_export_mean_error_m=float(np.abs(delta[subset]-target[subset]).mean()),
             count_prior_mean_errors_m={str(h):float(np.mean(np.abs(h*count_predictions[subset]-target[subset])))
                                        for h in (.12,.15,.18)},
             direction_agrees=int((np.sign(count_predictions[subset])==np.sign(target[subset])).sum()))
print(result)
(args.output or Path(__file__).with_name(("count-unseen-ways.json" if args.unseen_ways else "count-new-flight.json" if args.new_flight else "count-original-flight.json") if args.count_test else "landing-flight-survey.json" if args.longitudinal else "landing-survey.json")).write_text(json.dumps(result,indent=2)+"\n")
