"""Record the mapped north edge and read McCone mesh blobs from the V21 place."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import field, group_bytes, open_mapping
from native_doe_north_portico import _native_blob
from worldblox.grid import Grid

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[3]
RELEASE = OUT.parents[1] / 'ground-photo-campus-v21-verified'
PLACE = RELEASE / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
EXPECTED = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
feature = 'w24025437'
with PLACE.open('rb') as stream:
    assert file_digest(stream, 'sha256').hexdigest() == EXPECTED
control = json.loads((RELEASE / 'Rebuilt/geometry/manifest.json').read_bytes())
origin = np.array(control['assembled_origin_east_up_south_m'])
scale = control['meters_per_stud']
grid = Grid(control['bounds_wsen'])
osm = json.loads((REPO / '.cache/osm/a34cccfeb0fa9cfd8466a8b1.json').read_bytes())['elements']
nodes = {item['id']: item for item in osm if item['type'] == 'node'}
way = next(item for item in osm if item['type'] == 'way' and item['id'] == 24025437)
assert way['nodes'][:2] == [260551491, 260551492]
ends = [[nodes[i]['lon'], nodes[i]['lat']] for i in way['nodes'][:2]]
a, b = np.array([grid.project(*point) for point in ends])
axis = (b - a) / np.linalg.norm(b - a)
north = np.array([axis[1], -axis[0]])
assert north[1] < 0
observed = {}
with open_mapping(PLACE) as mapping:
    _, _, manifest = field(mapping, 'manifest')
    assert manifest['metersPerStud'] == scale
    for row in manifest['meshes']:
        if feature not in row['node']:
            continue
        packed = group_bytes(mapping, 'Geometry', row['key'])
        corners = (geometry_columns(row, _native_blob(ET.fromstring(packed)))[0]
                   .astype(float) + row['center']) * scale + origin
        horizontal = corners[:, :, [0, 2]] - a
        station, depth, elev = horizontal @ axis, horizontal @ north, corners[:, :, 1]
        cut = ((station.max(1) >= 0) & (station.min(1) <= np.linalg.norm(b-a))
               & (np.max(abs(depth), axis=1) <= 2))
        observed[row['node']] = {
            'triangles': len(corners), 'xml_group_sha256': sha256(packed).hexdigest(),
            'within_2m_of_north_edge_triangles': int(cut.sum()),
            'north_strip_elevation_m': [float(elev[cut].min()), float(elev[cut].max())] if cut.any() else None,
        }
assert any('south_entry' in name for name in observed)
assert any('south_canopy' in name for name in observed)
data = {
    'place_sha256': EXPECTED, 'osm_way_version': way['version'], 'osm_north_endpoints_lon_lat': ends,
    'north_edge_m': float(np.linalg.norm(b-a)), 'north_edge_assembly_east_south_m': [a.tolist(), b.tolist()],
    'meters_per_stud': scale, 'assembled_origin_east_up_south_m': origin.tolist(), 'meshes': observed,
}
(OUT / 'v21-readback.json').write_text(json.dumps(data, indent=2) + '\n')
print(json.dumps(data, indent=2))
