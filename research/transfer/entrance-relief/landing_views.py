"""Screen cached street cameras for actual sight lines to the three measured landings."""
import gzip
import json
from pathlib import Path

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString
from worldblox.grid import Grid
from worldblox.mapdata import load_map

grid=Grid()
buildings,scenery,_=load_map(grid,Path('.cache/osm'))
walls=STRtree([b[1] for b in buildings])
catalog=json.load(gzip.open('research/berkeley/kartaview-camera-metadata.json.gz'))
cameras=[dict(zip(catalog['columns'],v)) for v in catalog['rows']]
rows=[]
for d in (d for g in scenery.entrances.values() for d in g if d.node in (12752956755,12865714328,12632518271)):
    near=[];clear=[]
    for cam in cameras:
        if cam['heading'] is None:continue
        p=np.array(grid.project(float(cam['lng']),float(cam['lat'])))
        vec=d.origin-p;dist=np.linalg.norm(vec)
        if not 1<dist<65 or -vec@d.normal/dist<.2:continue
        angle=(np.degrees(np.arctan2(vec[0],-vec[1]))-float(cam['heading'])+180)%360-180
        if abs(angle)>50:continue
        ray=LineString([p,d.origin+.35*d.normal])
        rec=dict(camera=cam['id'],sequence=cam['sequenceId'],distance_m=dist,angle_deg=angle)
        near.append(rec)
        if not len(walls.query(ray,predicate='intersects')):clear.append(rec)
    rows.append(dict(node=d.node,in_view=len(near),unblocked_by_footprints=len(clear),nearest=sorted(clear,key=lambda r:r['distance_m'])[:6]))
print(json.dumps(rows,indent=2))
