import json
from pathlib import Path
import numpy as np
import shapely
from worldblox.grid import Grid
from worldblox.architectural_facade import WallFrame
from returns_fit import extract

root = Path('build/berkeley-campus-detail/bancroft-entrance')
key='w24024508-e0001'
e=json.loads(Path('build/wall-observability/edges.json').read_text())['features'][key]
a=np.asarray(e['start'])
ax=np.asarray(e['axis'])
out=np.asarray(e['outward'])
region=shapely.Polygon(a+np.array([[27.5,.2],[59,.2],[59,2],[27.5,2]])@np.stack([ax,out]))
for when, src in [('new','CA_AlamedaCo_3_2021'),('old','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
 vals=extract(Grid(),region,src,classes=(2,0,1,6,8,12,13,17), point_source_ids=True)
 vals[:,:2]=(vals[:,:2]-a)@np.stack([ax,out],axis=1)
 np.save(root/(when+'-connector-points.npy'), vals)
 print(when, len(vals),flush=True)
 for station in [22,24,25,26,27,28,29,30,31,32]:
  print('s',station,end=' ',flush=True)
  for dist in np.arange(.0,8.11,.5):
   hit=vals[(abs(vals[:,0]-station)<.75)&(abs(vals[:,1]-dist)<.28)&(vals[:,2]>92)&(vals[:,2]<96.75)]
   near=hit[(hit[:,3]==hit[:,4]),2]
   if len(near): print(f"{dist:3.1f}:{np.median(near):.2f}/{len(near)}",end=' ',flush=True)
  print(flush=True)
