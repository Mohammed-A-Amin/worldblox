"""Check native Foothill observations and record an empty merge scope."""
import hashlib
import json
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
root = out.parent.parent / 'ground-photo-campus-v21-verified'
baseline = root / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
manifest = root / 'Rebuilt/geometry/manifest.json'
audit_path = root / 'V21 Route centerline audit.json'
expected = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
with baseline.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected

readback = json.loads((out / 'survey-readback.json').read_text())
audit = {row['way']: row for row in json.loads(audit_path.read_text())['routes']}
map_path = Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
map_data = json.loads(map_path.read_text())['elements']
routes = {}
for way, row in readback.items():
    for key in ('positions', 'buried_over_2cm'):
        assert row[key] == audit[way][key]
    buried = [s for s in row['station_readback'] if s['ground_m'] - s['route_m'] > .02]
    ground = sorted({key.rsplit(':', 1)[0] for s in buried for key in s['ground_hits']})
    paving = sorted({key.rsplit(':', 1)[0] for s in buried for key in s['route_hits']})
    assert ground == ['r00_c08_ground']
    assert paving == ['r00_c08_concrete_2']
    depth = [s['ground_m'] - s['route_m'] for s in buried]
    tags, = [obj['tags'] for obj in map_data if obj['type'] == 'way' and obj['id'] == int(way[1:])]
    routes[way] = dict(positions=row['positions'], buried=len(buried), burial_range_m=[min(depth), max(depth)],
                       ground=ground, paving=paving, frozen_osm_tags=tags)
    assert 'step_count' not in tags

screen = {}
for way, spans in {'w25947073': [(4, 6), (28, 32)],
                   'w25947076': [(6, 8), (28, 30), (30, 32), (32, 34), (34, 36), (36, 38)]}.items():
    screen[way] = {}
    for path in sorted(out.glob(f'{way}-*.npz')):
        with np.load(path) as data:
            z = data['points'][:, 2]
            route, ground, station, lateral = (data[k] for k in ('route', 'ground', 'station', 'lateral'))
        improvement = abs(ground-z) - abs(route-z)
        buried = ground > route + .02
        results = {}
        for start, end in spans:
            result = {}
            span = buried & (station >= start) & (station < end)
            for name, low, high in [('negative_outer', -2, -.8), ('negative_inner', -.8, -.3),
                                    ('center', -.3, .3), ('positive_inner', .3, .8),
                                    ('positive_outer', .8, 2), ('all', -2, 2)]:
                keep = span & (lateral >= low) & (lateral < high)
                result[name] = {'returns': int(keep.sum()),
                                'mae_reduction_m': float(improvement[keep].mean()) if keep.any() else None}
            results[f'{start}-{end}'] = result
        screen[way][path.stem.split('-', 1)[1]] = results

receipt = dict(
    status='candidate_hold', merge_eligible=False, tile='r00_c08', ways=list(routes),
    baseline_sha256=expected, merge_spec=None,
    packed_readback=dict(changed_nodes=[], changed_placements=[], routes=routes),
    survey_screen=screen,
    decision='Hold both routes. Both surveys favor the existing paving height in parts of w25947076, especially 30–34 m, but support is uneven on the two flanks and at the span transitions. The available ground photos do not register those edges and transitions to either mapped way. No route-level stair count or lighting tag is present in the frozen map.',
    sources=dict(manifest=str(manifest), route_audit=str(audit_path), frozen_osm=str(map_path.resolve()),
                 native_samples='survey-readback.json',
                 lidar_2021='https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json',
                 lidar_2018='https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json',
                 ground_reference='Cached 1993 Progressive Architecture pages 50–53 and 2002–03 campus album views, as catalogued in ../193-construction/SOURCES.md'),
    limitations='The vertical comparison samples non-withheld class-2 returns and only reports the idealized replacement of terrain by existing paving where both packed layers hit. These returns can mix treads and banks. No native patch was created or walked in Studio.',
)
(out / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
print('V21 SHA-256 and both packed burial counts verified. Hold receipt written.')
