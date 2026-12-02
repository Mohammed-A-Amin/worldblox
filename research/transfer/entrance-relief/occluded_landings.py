"""Screen last returns near the modeled approach at the two worst fully paved sills."""
from doorway_returns import HERE, measurements, extract
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Point
from worldblox.grid import Grid
from worldblox.mapdata import load_map

grid=Grid()
_,scenery,_=load_map(grid,Path('.cache/osm'))
doors={d.node:d for group in scenery.entrances.values() for d in group}
rows=json.loads((HERE/'low-paving-cli-contacts.json').read_bytes())['rows']
eligible=[r for r in rows if all(v is not None for v in r['paving_m'][:5])]
worst=sorted(eligible,key=lambda r:max(abs(v-r['threshold']) for v in r['paving_m'][:5]),reverse=True)[:2]
for r in worst:
    door=doors[r['node']]
    for label,source in [('new','CA_AlamedaCo_3_2021'),('older','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
        data=extract(grid,Point(door.origin).buffer(3),source,classes=(0,1,2,6),point_source_ids=True)
        # The sill bounds the search in height but does not set the fitted plane.
        data=data[(data[:,3]==data[:,4])&(abs(data[:,2]-r['threshold'])<.65)]
        r[label]=dict(all_strips=measurements(door,data,np.arange(len(data))),strips={})
        for strip in np.unique(data[:,5]):
            r[label]['strips'][int(strip)]=measurements(door,data,np.where(data[:,5]==strip)[0])
print(json.dumps(worst,indent=2))
