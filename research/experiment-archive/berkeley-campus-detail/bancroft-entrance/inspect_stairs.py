import json
from pathlib import Path

import numpy as np
import shapely
from shapely import Point

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.architectural_facade import WallFrame
from worldblox.survey import prepare_survey
from worldblox.experiment import mesh_heights
from grade_native_crossings import local_meshes

f="w24024508"
key=f+"-e0001"
m=json.loads(Path('build/wall-observability/edges.json').read_text())['features'][key]
a=np.asarray(m["start"])
frame=WallFrame.from_edge(a,a+m["length_m"]*np.asarray(m["axis"]))
print(m, flush=True)
grid=Grid()
cache=Path('.cache')
_, scenery, _=load_map(grid,cache/'osm',building_passages=True)
mid=a+frame.along*frame.length/2
print('center',mid,grid.lonlat(*mid),frame.outward,flush=True)
for f in scenery.features:
 if f.geometry.distance(Point(mid))>16:continue
 p=f.centerline if f.centerline is not None else f.geometry
 coords=shapely.get_coordinates(p)-a
 s=coords@frame.along
 d=coords@frame.outward
 if s.max()<15 or s.min()>40 or d.max()<0 or d.min()>17:continue
 print(f.id,f.kind,f.material,round(f.geometry.distance(Point(mid)),2),np.c_[s,d].round(2).tolist()[:10],f.tags,flush=True)
b=Path('build/berkeley-campus-detail/refined')
g=local_meshes(b,mid,20)
survey=prepare_survey(grid,cache/'worldblox',source='alameda',imagery=False)
d=np.arange(0,12.01,.2)
for s in (19.5,21.5,23.5,25.5,27.5,29.5,31.5,33.5):
 xy=a+s*frame.along+d[:,None]*frame.outward
 print('Profile',s,flush=True)
 for k,m in g.items():
  if k not in {'ground','walking','paving'}:continue
  print(k,mesh_heights(m,xy).round(3).tolist(),flush=True)
 print('2021',survey.surface(*xy.T).round(3).tolist(),flush=True)
 print('2018',survey.reference_surface(*xy.T).round(3).tolist(),flush=True)
