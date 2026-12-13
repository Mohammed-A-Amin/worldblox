from pathlib import Path
import numpy as np
import shapely
import trimesh

from audit_native_campus import building_triangles
from benchmark_native import load_place, once, read
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.roof_fit import roof_observation_mask
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers
from worldblox.export import write_json

root=Path("build/berkeley-campus-detail/ground-photo-campus")
m=read(root/"Rebuilt/geometry/manifest.json")
origin=np.asarray(m["assembled_origin_east_up_south_m"])
raw,*_=building_triangles(load_place(once(root)),m["features"],origin,{})
grid=Grid(m["bounds_wsen"])
features,scenery,_=load_map(grid,Path(".cache/osm"),building_passages=True)
survey=prepare_survey(grid,Path(".cache/worldblox"),source="alameda",imagery=False)
trees=shapely.union_all([f.geometry for f in scenery.features if f.kind in ("tree","grove")])
results={}
for fid,footprint,_ in features:
    if fid not in ("w24024508","r21101411"):
        continue
    footprint=footprint.intersection(grid.polygon).buffer(-.75)
    xy=raster_centers(footprint.bounds,1.,(.5,.5))
    xy=xy[shapely.contains_xy(footprint,*xy.T)]
    observed=survey.reference_surface(*xy.T)
    good=np.isfinite(observed)&(observed>survey.ground(*xy.T)+1.4)
    good&=roof_observation_mask(survey,xy)&~shapely.intersects_xy(trees,*xy.T)
    xy=xy[good]
    verts=np.concatenate(raw[fid]).reshape(-1,3)
    mesh=trimesh.Trimesh(verts,np.arange(len(verts)).reshape(-1,3),process=False)
    base=mesh_heights(mesh,xy)
    absent=xy[~np.isfinite(base)]
    x=0.00003
    alt=np.stack([mesh_heights(mesh,absent+d) for d in [[x,0],[-x,0],[0,x],[0,-x]]])
    repaired=np.isfinite(alt).sum(axis=0)
    results[fid]=dict(eligible=len(xy),strict_missing=len(absent),recovered_within_30um=int((repaired>0).sum()),
                      recovered_from_two_directions=int((repaired>1).sum()),
                      still_missing=int((repaired==0).sum()))
write_json(root/"roof-seam-precision.json",results)
print(results)
