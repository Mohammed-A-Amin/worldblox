import json, numpy as np, shapely,sys
from pathlib import Path
from shapely.geometry import shape
from collections import defaultdict, Counter
from worldblox.grid import Grid
from worldblox.global_survey import prepare_global_survey
p=Path("build/san-francisco-detailed"); src=Path(".cache/san-francisco")
sel=json.loads((p/"selection.json").read_bytes()); frame=Grid(sel["frame_bounds_wsen"]); native=src/'detailed-cache/worldblox'
land=shapely.transform(shape(json.loads((src/'land.geojson').read_bytes())['geometry']),frame.project,interleaved=False); gs=list(land.geoms)
stats=defaultdict(list)
for d in sel['districts']:
 if not d['land_components']:continue
 cached=prepare_global_survey(Grid(d['bounds_wsen']),native)
 x0,z0=frame.project(d['bounds_wsen'][0],d['bounds_wsen'][3]);x1,z1=frame.project(d['bounds_wsen'][2],d['bounds_wsen'][1])
 for i in d['land_components']:
  step=5 if i else 20
  gx0,gz0,gx1,gz1=gs[i].bounds
  x=np.arange(np.floor(max(gx0,x0)/step)*step+step/2,min(gx1,x1),step);z=np.arange(np.floor(max(gz0,z0)/step)*step+step/2,min(gz1,z1),step)
  x,z=np.meshgrid(x,z);keep=(x>=x0)&(z>=z0)&shapely.contains_xy(gs[i],x,z)
  if not np.any(keep):continue
  lon,lat=frame.lonlat(x[keep],z[keep]);local_x,local_z=cached.grid.project(lon,lat)
  stats[i].append((cached.ground(local_x,local_z),cached.landcover(local_x,local_z)))
report=[]
for i,geom in enumerate(gs):
 hs=np.concatenate([h for h,_ in stats[i]]);cs=np.concatenate([c for _,c in stats[i]]); lon,lat=frame.lonlat(*geom.representative_point().coords[0]);
 report.append(dict(component=i,probe_spacing_m=5 if i else 20,interior_samples=len(hs),coordinate=[float(lon),float(lat)],land_cover_water=int((cs==80).sum()),land_cover_nodata=int((cs==0).sum()),height_min_p50_max_m=[float(k) for k in np.quantile(hs,[0,.5,1])]))
(p/'land-source-support.json').write_text(json.dumps(dict(method="Original stock district global survey sampled inside each Census land polygon, respecting each district's bounds. Categorical ESA WorldCover versus Census geographic land is a difference between two sources, not confirmed parcel or mesh ground truth.",components=report),indent=2)+'\n')
for r in report:
 print(r['component'],r['interior_samples'],round(r['land_cover_water']/r['interior_samples']*100,1),[round(k,1) for k in r['height_min_p50_max_m']])
