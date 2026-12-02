"""Compare footprint hypotheses to external mapped surfaces, exposed aerial samples and actual exported triangles."""
from pathlib import Path
import json

import numpy as np
import shapely
from shapely.geometry import shape, LineString
from shapely.ops import unary_union
import trimesh

from trial import candidates
from worldblox.buildings import _lattice
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

before=Path("build/berkeley-bike-stands"); after=Path("build/berkeley-rack-surfaces")
manifest=json.loads((before/"manifest.json").read_bytes())
grid=Grid(manifest["bounds_wsen"])
origin=np.array(manifest["assembled_origin_east_up_south_m"])
feats,scenery,src=load_map(grid,Path(".cache/osm"))
pads=candidates(grid,Path(".cache/osm"),feats,scenery,src)
global_obs=prepare_survey(grid,Path(".cache/worldblox"),source="global")
local=prepare_survey(grid,Path(".cache/worldblox"),source="alameda")
def reference(layer):
    data=json.loads(Path(f".cache/campus-surface-audit/berkeley-{layer}.geojson").read_text())
    return unary_union([shapely.make_valid(shapely.transform(shape(f["geometry"]),grid.project,interleaved=False)) for f in data])
street=reference(38); landscape=reference(12)
rows={}; keys=[]; points=[]
for fid,poly,boundary in pads:
    xy=_lattice(poly,.5)
    if len(xy)==0:continue
    pts=shapely.points(xy)
    cover=global_obs.landcover(*xy.T)
    veg=np.isin(cover,[10,20,30,40,90,95,100])
    rgb=local.color(*xy.T).astype(float); nir=local.nir(*xy.T).astype(float)
    red=rgb[:,0]; ndvi=(nir-red)/np.maximum(1,nir+red)
    clearance=local.surface(*xy.T)-local.observed_ground(*xy.T)
    exposed=np.isfinite(clearance)&(abs(clearance)<1.5)&(rgb.mean(axis=1)>45)
    high=(ndvi>.35)&exposed; low=(ndvi<.08)&exposed
    rows[fid]=dict(boundary=boundary,area_m2=poly.area,sites=len(xy),global_vegetation=int(veg.sum()),
                   campus_street_area_m2=street.intersection(poly).area,campus_landscape_area_m2=landscape.intersection(poly).area,
                   exposed=int(exposed.sum()),high_ndvi=int(high.sum()),low_ndvi=int(low.sum()),
                   vegetation_to_low_ndvi=int((veg&low).sum()),vegetation_to_high_ndvi=int((veg&high).sum()))
    points.extend(xy);keys.extend([fid]*len(xy))
xy=np.asarray(points); keys=np.asarray(keys)
for prefix,folder in (("before",before),("after",after),("stands_only",Path("build/berkeley-rack-surfaces-gated"))):
    scene=trimesh.load(folder/"campus.glb",process=False)
    h={k:np.full(len(xy),np.nan) for k in ("concrete","ground")}
    for node in scene.graph.nodes_geometry:
        kind="ground" if node.endswith("_ground") else "concrete" if "_concrete_" in node else None
        if not kind:continue
        mat,k=scene.graph[node]
        m=scene.geometry[k].copy();m.apply_transform(mat);m.apply_translation(origin)
        lo,hi=m.bounds[:,[0,2]]
        ix=((xy>=lo)&(xy<=hi)).all(axis=1)
        if ix.any(): h[kind][ix]=np.fmax(h[kind][ix],mesh_heights(m,xy[ix]))
    relief=h["concrete"]-h["ground"]
    for fid,row in rows.items():
        row[prefix+"_near_grade_concrete"]=int(((keys==fid)&(relief>=-.001)&(relief<.10)).sum())
transects={}
for f in scenery.features:
    if f.kind!="bike_stands" or f.id not in rows:continue
    line=f.centerline
    p=line.interpolate(.5,normalized=True)
    tangent=np.subtract(line.interpolate(.55,normalized=True).coords[0],line.interpolate(.45,normalized=True).coords[0])
    normal=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
    center=np.asarray(p.coords[0])
    cut=LineString([center-20*normal,center+20*normal])
    spans=[part for part in shapely.get_parts(cut.intersection(street)) if part.geom_type=="LineString" and part.distance(p)<1e-5]
    transects[f.id]=dict(estimated_strip_m=1.1,reference_span_m=max((s.length for s in spans),default=0),search_cap_m=40)
Path(__file__).with_name("transects.json").write_text(json.dumps(transects,indent=2)+"\n")
Path(__file__).with_name("berkeley.json").write_text(json.dumps(rows,indent=2)+"\n")
print({k:round(sum(r[k] for r in rows.values()),2) for k in next(iter(rows.values())) if k!="boundary"})
