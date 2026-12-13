"""Register west and east entrance controls and read their native and survey support."""
import base64
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from shapely.geometry import Point

from benchmark_native import geometry_columns, once
from merge_checked_native import field, group_bytes, open_mapping
from returns_fit import extract
from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent.parent / 'ground-photo-campus-v21-verified'
BASE = once(BUILD)
EXPECTED = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
with BASE.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == EXPECTED
manifest = json.loads((BUILD / 'Rebuilt/geometry/manifest.json').read_text())
origin = np.array(manifest['assembled_origin_east_up_south_m'])
grid = Grid(manifest['bounds_wsen'])
osm = json.loads(Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json').read_text())['elements']
way = next(item for item in osm if item['type'] == 'way' and item['id'] == 24024353)
nodes = {item['id']: item for item in osm if item['type'] == 'node'}

def coord(node):
    item = nodes[node]
    return np.array(grid.project(item['lon'], item['lat']))

footprint = np.array([coord(node) for node in way['nodes']])
print([(node, nodes[node].get('tags'), xyz.round(3).tolist()) for node, xyz in zip(way['nodes'], footprint)], flush=True)
start, end = coord(260542085), coord(260542084)
entrance = coord(12646995362)
along = (end - start) / np.linalg.norm(end - start)
out = np.array([along[1], -along[0]])
frame = np.stack([along, out])
print('west', entrance, 'frame', frame, flush=True)
result = {'sha256': EXPECTED, 'bounds_wsen': manifest['bounds_wsen'],
          'origin_east_up_south_m': origin.tolist(), 'west_entrance_node': 12646995362,
          'west_entrance_east_south_m': entrance.tolist(), 'axis_and_outward_east_south': frame.tolist(),
          'controls': dict(zip(map(str, way['nodes']), footprint.tolist())),
          'west_mapping_station_from_south_end_m': float((entrance - start) @ along)}

def local(xyz):
    return (xyz - entrance) @ frame.T

with open_mapping(BASE) as mapping:
    meta = field(mapping, 'manifest')[2]
    result['meters_per_stud'] = meta['metersPerStud']
    for item in meta['meshes']:
        if 'w24024353' not in item['node']:
            continue
        payload = b''.join(re.findall(rb'<string name="Value">([^<]+)', group_bytes(mapping, 'Geometry', item['key'])))
        packed = geometry_columns(item, base64.b64decode(payload, validate=True))
        points = (packed[0].astype(float) + item['center']) * meta['metersPerStud'] + origin
        station = local(points[..., [0, 2]])
        np.savez(HERE / (item['key'] + '.npz'), points=points, positions=station, normals=packed[1])
        print(item['key'], item['node'], points.min((0,1)).round(2), points.max((0,1)).round(2), flush=True)
result['survey'] = {}
for source in ['CA_AlamedaCo_3_2021', 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018']:
    cloud = extract(grid, Point(entrance).buffer(14), source)
    stations = local(cloud[:,:2])
    np.savez(HERE / (source + '.npz'), points=cloud, positions=stations)
    records = []
    for depth in range(9):
        take = (abs(stations[:,0]) < 3) & (stations[:,1] >= depth) & (stations[:,1] < depth + 1)
        levels = cloud[take,2]
        records.append({'outward_m': [depth,depth+1], 'returns': len(levels),
                        'elevation_quantiles_m': np.quantile(levels,[0,.25,.5,.75,1]).round(3).tolist() if len(levels) else []})
    result['survey'][source] = records
(HERE / 'controls.json').write_text(json.dumps(result, indent=2) + '\n')
