"""Test measured tread elevations on one mapped flight using separate airborne surveys."""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh

from returns_fit import extract
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count
from worldblox.experiment import mesh_heights

folder=Path(sys.argv[1])
meta=json.loads((folder/'manifest.json').read_bytes())
grid=Grid(meta['bounds_wsen'])
_,scenery,_=load_map(grid,Path('.cache/osm'))
fid='w407995244'
flight=next(f for f in scenery.features if f.id==fid and f.kind=='steps')
line=flight.centerline
n=_stair_count(flight)
xy=shapely.get_coordinates(shapely.line_interpolate_point(line,(np.arange(n)+.5)*line.length/n))
scene=trimesh.load(folder/'campus.glb',process=False)
base=np.full(n,np.nan)
for node in scene.graph.nodes_geometry:
    if '_'+flight.material+'_' not in node:
        continue
    tr,key=scene.graph[node];mesh=scene.geometry[key].copy(); mesh.apply_transform(tr)
    mesh.apply_translation(meta['assembled_origin_east_up_south_m'])
    if ((xy.min(axis=0)>mesh.bounds[1,[0,2]])|(xy.max(axis=0)<mesh.bounds[0,[0,2]])).any():
        continue
    base=np.fmax(base,mesh_heights(mesh,xy))
profiles={}
raw_profile={}
for role,dataset in [('construction','CA_AlamedaCo_3_2021'),('older','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
    pts=extract(grid,flight.geometry,dataset,classes=(0,1,2,8))
    near=shapely.distance(line,shapely.points(pts[:,:2]))<.30*flight.geometry.area/line.length
    at=shapely.line_locate_point(line,shapely.points(pts[:,:2]))*n/line.length
    idx=at.astype(int).clip(0,n-1)
    keep=near & (np.abs(at-idx-.5)<.30) & (pts[:,3]==pts[:,4]) & (abs(pts[:,2]-base[idx])<1.)
    along = near & (pts[:,3]==pts[:,4]) & (abs(pts[:,2]-base[idx])<1.)
    raw_profile[role]=(at[along]*line.length/n,pts[along,2])
    profiles[role]=[]
    for j in range(n):
        z=pts[keep & (idx==j),2]
        profiles[role].append(dict(count=len(z),height=float(np.median(z)) if len(z)>=3 and np.ptp(np.quantile(z,[.25,.75]))<=.12 else None))
def heights(key):
    return np.array([r['height'] if r['height'] is not None else np.nan for r in profiles[key]])
a,b=heights('construction'),heights('older')
ok=np.isfinite(a+b+base)
report=dict(way=fid,tags=flight.tags,treads=n,construction_supported=int(np.isfinite(a).sum()),older_supported=int(np.isfinite(b).sum()),paired=int(ok.sum()),
            baseline_mae_m=float(abs(base[ok]-b[ok]).mean()) if ok.any() else None,
            measured_mae_m=float(abs(a[ok]-b[ok]).mean()) if ok.any() else None,
            baseline_m=[float(v) if np.isfinite(v) else None for v in base],profiles=profiles)
Path(__file__).with_name('tread-evidence.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k not in ('profiles','baseline_m')})

# Estimate where the mapped flight starts and ends within a way that may include landings.
at,z=raw_profile['construction']
bins=np.floor(at/.10).astype(int)
stations=np.array([np.median(at[bins==i]) for i in np.unique(bins)])
tops=np.array([np.median(z[bins==i]) for i in np.unique(bins)])
def levels(at,start,run):
    return np.clip(np.floor((at-start)/run)+1,0,n)
best=None
for run in np.arange(.20,min(.61,line.length/n)+.001,.025):
    for start in np.arange(0,line.length-(n-1)*run,.05):
        idx=levels(stations,start,run)
        if len(np.unique(idx))<n:
            continue
        A=np.column_stack((np.ones(len(idx)),idx))
        height,rise=np.linalg.lstsq(A,tops,rcond=None)[0]
        if not -.24<=rise<=-.08:
            continue
        loss=float(np.abs(tops-height-rise*idx).mean())
        if best is None or loss<best[0]:
            best=(loss,start,run,height,rise)
if best:
    loss,start,run,height,rise=best
    at,z=raw_profile['older']
    refxy=shapely.get_coordinates(shapely.line_interpolate_point(line,at))
    current=np.full(len(at),np.nan)
    for node in scene.graph.nodes_geometry:
        if '_'+flight.material+'_' not in node:
            continue
        tr,key=scene.graph[node];mesh=scene.geometry[key].copy();mesh.apply_transform(tr);mesh.apply_translation(meta['assembled_origin_east_up_south_m'])
        if ((refxy.min(axis=0)>mesh.bounds[1,[0,2]])|(refxy.max(axis=0)<mesh.bounds[0,[0,2]])).any():
            continue
        current=np.fmax(current,mesh_heights(mesh,refxy))
    mask=np.isfinite(current)
    candidate=height+rise*levels(at,start,run)
    report['short_flight']=dict(way_length_m=line.length,first_drop_m=start,tread_run_m=run,
        rise_m=rise,upper_landing_height_m=height,construction_bins=len(tops),construction_mae_m=loss,
        older_points=int(mask.sum()),centerline_mesh_mae_m=float(np.abs(current[mask]-z[mask]).mean()),
        fitted_profile_mae_m=float(np.abs(candidate[mask]-z[mask]).mean()))
    Path(__file__).with_name('tread-evidence.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['short_flight'])
