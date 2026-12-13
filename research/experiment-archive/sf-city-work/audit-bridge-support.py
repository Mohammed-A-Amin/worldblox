import sys,json,sqlite3
import shapely,numpy as np
from pathlib import Path
from shapely.geometry import box
from worldblox.mapdata import load_map
from worldblox.grid import Grid
from worldblox.global_survey import prepare_global_survey
p=Path('build/san-francisco-detailed');cache=Path('.cache/san-francisco/detailed-cache'); plan=json.loads((p/'selection.json').read_bytes()); db=sqlite3.connect('file:.cache/san-francisco/features.sqlite?mode=ro',uri=True)
targs=dict((i,shapely.from_wkb(wkb)) for i,wkb in db.execute("select id,geom from features where kind='road' and json_extract(tags,'$.name')='Golden Gate Bridge' and json_extract(tags,'$.bridge')='yes'")); rows=[]
for d in plan['districts']:
 w,s,e,n=d['bounds_wsen']; bounds=box(w,s,e,n)
 if not any(v.intersects(bounds) for v in targs.values()):continue
 g=Grid(d['bounds_wsen']); mapped=load_map(g,cache/'osm')[1];survey=prepare_global_survey(g,cache/'worldblox');
 for f in mapped.features:
  if f.id not in targs or f.kind!='bridge':continue
  section=f.centerline.intersection(g.polygon)
  if section.is_empty or section.length<3:continue
  stations=[section.interpolate(i,normalized=True) for i in np.linspace(.02,.98,41)];t=shapely.line_locate_point(f.centerline,stations,normalized=True)
  ends=np.array([f.centerline.coords[0],f.centerline.coords[-1]]);h=survey.ground(ends[:,0],ends[:,1]); est=h[0]+(h[-1]-h[0])*t+.38
  mid=stations[len(stations)//2];ll=g.lonlat(mid.x,mid.y);rows.append(dict(district=d['id'],way=f.id,midpoint_lonlat=[float(k) for k in ll],computed_stock_road_height_range_m=[float(est.min()),float(est.max())],median_road_height_m=float(np.median(est)),linear_end_heights_m=h.tolist(),source_is_measured_deck=f.deck_plane is not None))
for r in rows:print(r['district'],r['way'],r['midpoint_lonlat'],r['computed_stock_road_height_range_m'])
(p/'golden-gate-source-support.json').write_text(json.dumps(dict(method="Replay the stock mapdata._bridge endpoint-ground interpolation on the mapped motorways crossing each selected district. Prediction from the original compiler's own field and map snapshots; not a Studio observation.",rows=rows),indent=2)+'\n')
