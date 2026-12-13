"""Read the pinned west wall envelope and survey coverage without changing the place."""
import base64
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from audit_native_walls import streamed_values
from benchmark_native import geometry_columns, once
from native_surveyed_eaves import from_triangles
from surveyed_crossings import checksum

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'ground-photo-campus-v21-verified'
BASE_HASH = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
HOST = 'r03_c02_r94099_0_0_0_building'
EDGE_IDS = ['r94099-e0002', 'r94099-e0021', 'r94099-e0023', 'r94099-e0024']

place = once(BASE)
assert checksum(place) == BASE_HASH
manifest = json.loads((BASE / 'Rebuilt/geometry/manifest.json').read_bytes())
origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
scale = manifest['meters_per_stud']
meta = json.loads(place.with_name('conversion.json').read_bytes())
assert scale == meta['metersPerStud'] == .28
names = {HOST + '-wall-finish', 'Collision-' + HOST}
rows = {r['key']: r for r in meta['meshes'] if r['node'] in names}
assert {r['node'] for r in rows.values()} == names
raw = defaultdict(list)
for (_, key, chunk), value in streamed_values(place, {'Geometry'}, keys=rows):
    raw[key].append((chunk, value))
geom = {}
for key, row in rows.items():
    payload = base64.b64decode(''.join(v for _, v in sorted(raw[key])))
    assert payload
    geom[row['node']] = (geometry_columns(row, payload)[0] + row['center']) * scale + origin

observation_dir = HERE.parents[2] / 'wall-observability'
edges = json.loads((observation_dir / 'edges.json').read_bytes())['features']
surveys = {name: np.load(observation_dir / (name + '.npz'))
           for name in ('primary_lidar', 'evaluation_only_lidar')}
results = {}
for eid in EDGE_IDS:
    edge = edges[eid]
    axis, start, outward = (np.array(edge[k]) for k in ('axis', 'start', 'outward'))
    stations = np.linspace(2., edge['length_m'] - 2., 11)
    sample_y = [74., 78., 82., 85.]
    eyes = np.array([(s, y, 4.) for y in sample_y for s in stations])
    wall = {}
    for name, triangles in geom.items():
        horizontal = triangles[..., [0, 2]] - start
        g = np.stack((horizontal @ axis, triangles[..., 1], horizontal @ outward), axis=-1)
        mesh = from_triangles(g)
        hits, ray_idx, _ = mesh.ray.intersects_location(
            eyes, np.broadcast_to([0, 0, -1], eyes.shape), multiple_hits=False)
        depths = np.full(len(eyes), np.nan)
        depths[ray_idx] = hits[:, 2]
        wall[name] = [[round(float(d), 3) if np.isfinite(d) and d > -3. else None for d in row]
                      for row in depths.reshape(len(sample_y), len(stations))]
    survey = {}
    for name, file in surveys.items():
        s, d, y = file[eid][:, :3].T
        survey[name] = {'all_returns': len(s),
                        'above_76m_in_strip': int((y > 76).sum()),
                        'above_76m_within_0_3m_of_footprint': int(((y > 76) & (abs(d) < .3)).sum())}
    results[eid] = {'length_m': edge['length_m'], 'start_east_south_m': start.tolist(),
                    'outward': outward.tolist(), 'sample_stations_m': stations.round(3).tolist(),
                    'sample_elevations_m': sample_y, 'native_depth_m': wall, 'survey': survey}
(HERE / 'west-readback.json').write_text(json.dumps(
    {'base_sha256': BASE_HASH, 'origin': origin.tolist(), 'meters_per_stud': scale, 'edges': results},
    indent=2) + '\n')
