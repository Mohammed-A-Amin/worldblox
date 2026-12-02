"""Compare actual exported surfaces against both airborne survey dates, building by building."""
from pathlib import Path
import json
import argparse

import numpy as np
import trimesh

from worldblox import buildings
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

parser=argparse.ArgumentParser()
parser.add_argument("--oakland",action="store_true")
parser.add_argument("--storey-height",action="store_true")
args=parser.parse_args()
oakland=args.oakland
city="oakland" if oakland else "berkeley"
folders=[Path("build")/(city+suffix) for suffix in ("-irregular-roof-creases","-roof-height-half","-roof-height-full")]
if args.storey_height:
    folders=[Path("build")/(city+"-storey-"+v) for v in ("baseline","learned")]
scenes=[trimesh.load(p/"campus.glb",process=False) for p in folders]
manifest=json.loads((folders[0]/"manifest.json").read_text())
origin=np.array(manifest["assembled_origin_east_up_south_m"])
grid=Grid(manifest["bounds_wsen"])
if oakland:
    from worldblox.survey import Survey, _cached_scan
    cache=Path(".cache/worldblox/survey")
    ground,surface,_=_cached_scan(grid,cache,"CA_AlamedaCo_2_2021")
    # The 2010 coastal survey has no ground returns in the Mosswood box.
    obs=Survey(grid,ground,surface,None,None,None,None,{})
else:
    obs=prepare_survey(grid,Path(".cache/worldblox"),source="alameda")
surveys={"2021": (obs.observed_ground,obs.surface)}
if not oakland:
    surveys["2018"]=(obs.reference_ground,obs.reference_surface)
src=prepare_survey(grid,Path(".cache/worldblox"),source="global")
matches=json.loads((folders[-1]/"sources.json").read_text())["map"]["storey_height_trial" if args.storey_height else "height_fusion"]["matches"]
polys={fid:(p,t) for fid,p,t in load_map(grid,Path(".cache/osm"))[0]}
rows=[]
for f in manifest["features"]:
    fid=f["id"]
    if fid not in matches:continue
    p,t=polys[fid]
    interior=p.buffer(-1)
    if interior.is_empty:continue
    sites=buildings._lattice(interior,2)
    ring=buildings._lattice(p.buffer(8).difference(p.buffer(1)),1)
    if len(sites)<5 or not len(ring):continue
    model=buildings.prepare_building(p,t,src)
    elevations=[]
    for sc in scenes:
        n=f"{f['owner']}_{fid.replace(':','_')}_0_0_0_building"
        mat,k=sc.graph[n]
        mesh=sc.geometry[k].copy()
        mesh.apply_transform(mat)
        elevations.append(mesh_heights(mesh,sites-origin[[0,2]])+origin[1]-model.wall_ground)
    elevations=np.array(elevations)
    row=dict(id=fid,name=f.get("name"),east_half=p.centroid.x>=grid.width/2,**matches[fid])
    for year,(ground,top) in surveys.items():
        around=ground(*ring.T)
        if np.isfinite(around).sum()<8:continue
        truth=top(*sites.T)-np.nanmedian(around)
        valid=np.isfinite(truth)&(truth>1.4)&np.isfinite(elevations).all(axis=0)
        if valid.sum()<5:continue
        row[str(year)]=dict(sites=int(valid.sum()),errors=np.median(abs(elevations[:,valid]-truth[valid]),axis=1).tolist())
    rows.append(row)
summary={}
for year in surveys:
    for group in ("all","west","east"):
        sample=[r for r in rows if year in r and (group=="all" or r["east_half"]==(group=="east"))]
        if not sample:continue
        errors=np.array([r[year]["errors"] for r in sample])
        summary[year+"_"+group]=dict(buildings=len(sample),sites=sum(r[year]["sites"] for r in sample),median=np.median(errors,axis=0).tolist(),p90=np.quantile(errors,.9,axis=0).tolist(),better=(errors<errors[:,0:1]-.01).sum(axis=0).tolist(),worse=(errors>errors[:,0:1]+.01).sum(axis=0).tolist())
out=Path(__file__).with_name("oakland-results.json" if oakland else "results.json")
order=["floor_count","half_blend","full_atlas"]
if args.storey_height:
    out=out.parent.parent/"storey-height"/(city+".json")
    order=["fixed_3.2m","learned"]
write_json(out,dict(order=order,matches=len(matches),summary=summary,buildings=rows))
print(summary)
for r in rows:
    if r["id"] in {"w410353251","w410353255"}:print(r)
