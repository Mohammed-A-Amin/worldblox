"""Check if packed source seams can be welded prior to closed floor collision slicing."""
from pathlib import Path
import json
import numpy as np
from shapely import Point
import trimesh

from check_host import HERE, NATIVE, FRAME_START, FRAME_ALONG, FRAME_OUT, fixture, mesh_of
from worldblox.grid import Grid
from worldblox.mapdata import load_map

origin,pose,source,placements,walk,support,unchanged=fixture()
for key,original in support.items():
    print(key,flush=True)
    for precision in (7,6,5,4,3,2):
        m=original.copy()
        m.merge_vertices(digits_vertex=precision)
        m.update_faces(m.nondegenerate_faces())
        print(precision,len(m.faces),m.is_volume,m.is_watertight,m.euler_number,flush=True)

_,scene,_=load_map(Grid(),Path(".cache/osm"),building_passages=True)
center=FRAME_START+17*FRAME_ALONG
rows=[]
for f in scene.features:
    if f.geometry.distance(Point(center))>17 or f.centerline is None:
        continue
    if f.kind not in {"road","bridge","steps"}:
        continue
    p=np.asarray(f.centerline.coords)
    q=p-FRAME_START
    sd=np.c_[q@FRAME_ALONG,q@FRAME_OUT]
    if sd[:,0].min()<27 and sd[:,0].max()>7 and sd[:,1].min()<8 and sd[:,1].max()>-3:
        out=dict(id=f.id,kind=f.kind,tags=f.tags,station_depth_m=sd.round(4).tolist())
        rows.append(out)
        print(out,flush=True)
(HERE/"route-evidence.json").write_text(json.dumps(rows,indent=2)+"\n")
