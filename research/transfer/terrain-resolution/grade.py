"""Grade actual terrain and building roofs against 2018 LiDAR at common metric locations."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from worldblox.grid import Grid
from worldblox.experiment import mesh_heights
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("folders",type=Path,nargs="+")
parser.add_argument("--per-feature",action="store_true")
parser.add_argument("--output",type=Path,default=Path(__file__).with_name("grade.json"))
args=parser.parse_args()
manifest=json.loads((args.folders[0]/"manifest.json").read_bytes())
grid=Grid(manifest["bounds_wsen"])
reference=prepare_survey(grid,Path(".cache/worldblox"),source="alameda")
buildings,scene,_=load_map(grid,Path(".cache/osm"),building_passages=True)
walls=shapely.union_all([p for _,p,_ in buildings])
paths=shapely.union_all([f.geometry for f in scene.features if f.kind in {"steps","road"} and f.tags.get("highway") in {"steps","footway","pedestrian","path"}])
x,z=np.meshgrid(np.arange(1.5,grid.width,3),np.arange(1.5,grid.height,3))
xy=np.column_stack((x.ravel(),z.ravel()))
ground=reference.reference_ground(*xy.T)
surface=reference.reference_surface(*xy.T)
inside=shapely.intersects_xy(walls,*xy.T)
roofs=shapely.intersects_xy(walls.buffer(-1),*xy.T) & ((surface-ground)>2)
open_ground=~inside & np.isfinite(ground)
walks=shapely.intersects_xy(paths,*xy.T) & open_ground
# A roof blocks ground returns. This second mask uses the same external terrain
# for all variants and needs only an older above-ground return inside the wall.
from dem import snapshot
from scipy.ndimage import map_coordinates
dtm,info=snapshot(grid)
local_ground=map_coordinates(dtm,[xy[:,1]+info["margin_m"],xy[:,0]+info["margin_m"]],order=1,prefilter=False)
roof_areas=[p.buffer(-1) for _,p,_ in buildings]
matches=shapely.STRtree(roof_areas).query(shapely.points(xy),predicate="within")
owner=np.full(len(xy),-1)
owner[matches[0]]=matches[1]
broad_roofs=(owner>=0) & (surface>local_ground+2)
reports={}
for folder in args.folders:
    meta=json.loads((folder/"manifest.json").read_bytes())
    assert meta["bounds_wsen"]==manifest["bounds_wsen"]
    glb=trimesh.load(folder/"campus.glb",process=False)
    terrain,roof=np.full(len(xy),np.nan),np.full(len(xy),np.nan)
    for node in glb.graph.nodes_geometry:
        land=node.endswith("_ground")
        if not land and not node.endswith("_building"):
            continue
        transform,key=glb.graph[node];mesh=glb.geometry[key].copy()
        mesh.apply_transform(transform);mesh.apply_translation(meta["assembled_origin_east_up_south_m"])
        lo,hi=mesh.bounds[:,[0,2]]
        test=((xy>=lo)&(xy<=hi)).all(axis=1)
        if not land:
            test &= roofs | broad_roofs
        if test.any():
            arr=terrain if land else roof
            arr[test]=np.fmax(arr[test],mesh_heights(mesh,xy[test]))
    stats={}
    for name,eligible,actual,truth in [('open_ground',open_ground,terrain,ground),('walk_ground',walks,terrain,ground),('roof',roofs,roof,surface),('roof_surface_only',broad_roofs,roof,surface)]:
        err=(actual-truth)[eligible];err=err[np.isfinite(err)]
        stats[name]=dict(eligible=int(eligible.sum()),paired=len(err),bias_m=float(err.mean()),mae_m=float(np.abs(err).mean()),median_abs_m=float(np.median(np.abs(err))),p90_abs_m=float(np.quantile(np.abs(err),.9)))
    ok=broad_roofs & np.isfinite(roof)
    absolute=np.abs(roof-surface)
    means=[float(absolute[ok & (owner==i)].mean()) for i in np.unique(owner[ok]) if np.sum(ok & (owner==i))>=5]
    stats["roof_surface_only"]["buildings_with_five_sites"]=len(means)
    stats["roof_surface_only"]["median_per_building_mae_m"]=float(np.median(means))
    if args.per_feature:
        stats["feature_mae_m"]={str(buildings[i][0]):float(absolute[ok & (owner==i)].mean())
                                for i in np.unique(owner[ok]) if np.sum(ok & (owner==i))>=5}
    reports[folder.name]=stats
print({k:v["roof_surface_only"] for k,v in reports.items()})
args.output.write_text(json.dumps(dict(source=reference.provenance["evaluation_only_lidar"],reports=reports),indent=2)+"\n")
