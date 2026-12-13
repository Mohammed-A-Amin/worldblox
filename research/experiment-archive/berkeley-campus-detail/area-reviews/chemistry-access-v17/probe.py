from pathlib import Path
import json
import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union
import trimesh

from benchmark_native import geometry_columns, once
from fit_remaining_roofs import buffer_at
from merge_checked_native import open_mapping, field
from native_chemistry_west_deck import ORIGIN, SCALE, START, AXIS, OUT, GRADE, STAIR, terrace_geometry, volume, stair_strip
from worldblox.experiment import mesh_heights

OUTDIR = Path(__file__).resolve().parent


def prepare():
    from native_chemistry_west_deck import scene_map,STEP_PROFILES,COLORS
    from shapely.geometry import Polygon
    from shapely.ops import nearest_points
    grid, deck, paths = scene_map()
    pieces, old_deck, route = terrace_geometry()
    clip=Polygon(START+np.array([[-5,-.4],[53,-.4],[53,23.35],[-5,23.35]])@np.array([AXIS,OUT]))
    records=json.loads(Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json').read_bytes())["elements"]
    nodes={r["id"]:grid.project(r["lon"],r["lat"]) for r in records if r["type"]=="node"}
    gia=next(r for r in records if r["type"]=="way" and r["id"]==24025036)
    underground=Polygon([nodes[i] for i in gia["nodes"]])
    stair_shapes={}
    for number,(start,end,high,low,count,left,right) in enumerate(STEP_PROFILES,1):
        intervals=np.linspace(start,end,count+1)
        levels=np.linspace(high,low,count+1)[1:]
        for tread,(a,b,y) in enumerate(zip(intervals[:-1],intervals[1:],levels,strict=True),1):
            stair_shapes[f'south_flight_{number}_tread_{tread:02}']=(stair_strip(route,a,b,left,right),y)
    stair_shapes['upper_switchback_landing']=(stair_strip(route,6.92,14.84,.50,1.83),104.55)
    stair_shapes['lower_landing']=(stair_strip(route,19.76,21.65,.83,.87),101.96)
    stair_union=unary_union([shape for shape,_ in stair_shapes.values()])
    extended_deck=old_deck.union(deck.intersection(clip).intersection(underground))
    extended_deck=extended_deck.union(stair_strip(route,0,STEP_PROFILES[0][0],.20,2.37))
    extended_deck=extended_deck.difference(stair_union)
    pieces['elevated_paving']=(volume(extended_deck,GRADE,.24,'paving'),True)
    stair_shapes['elevated_paving']=(extended_deck,GRADE)
    return pieces,stair_shapes,extended_deck,route


if __name__=='__main__':
    from native_chemistry_west_deck import local_walkable, grade, _native_blob,children_by_name,_value
    import xml.etree.ElementTree as ET
    source=once(Path('build/berkeley-campus-detail/ground-photo-campus-v16-verified'))
    controls=json.loads((OUTDIR.parent/'chemistry-access-v16/v16-chemistry-access-screen.json').read_text())
    parts, shapes, deck, route=prepare()
    tree=ET.parse(source)
    payload=children_by_name(children_by_name(tree.getroot())['ReplicatedStorage'])['WorldbloxPreview']
    data=children_by_name(payload)
    meta=json.loads(_value(data['manifest']).text)
    ground=local_walkable(meta,children_by_name(data['Geometry']))
    addition=trimesh.util.concatenate([part for part,walkable in parts.values() if walkable])
    print("existing grade:",grade(addition,ground,deck,route))
    updated=trimesh.util.concatenate([ground,addition])
    for route_id, rec in controls.items():
        probes=rec['source_controls']
        xy=np.array([row[1:3] for row in probes])
        after=mesh_heights(updated,xy)
        truth=np.array([row[4] for row in probes])
        old=np.array([row[3] for row in probes])
        hit=abs(after-old)>.02
        if hit.any():
            print(route_id, len(truth),hit.sum(),np.mean(abs(old[hit]-truth[hit])),np.mean(abs(after[hit]-truth[hit])))
