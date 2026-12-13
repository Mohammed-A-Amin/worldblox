"""Record the terrain-clearance screen and verify the unchanged native handoff."""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np

out = Path(__file__).resolve().parent
root = out.parent.parent / 'ground-photo-campus-v19-verified'
baseline = root / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
patch = out / 'Foothill Pool Approach - V19 Hold.rbxlx'
expected = 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

assert sha(baseline) == expected
shutil.copyfile(baseline, patch)
assert sha(patch) == expected
results = json.loads((out/'survey-readback.json').read_text())
audit_path = root/'V19 Route centerline audit.json'
audit = {entry['way']: entry for entry in json.loads(audit_path.read_text())['routes']}
evidence = {}
for way, data in results.items():
    for key in ('positions', 'buried_over_2cm'):
        assert audit[way][key] == data[key]
    hits = [row for row in data['station_readback'] if row['ground_m']-row['route_m'] > .02]
    assert all(all(key.startswith('r00_c08_ground:') for key in row['ground_hits']) for row in hits)
    assert all(all(key.startswith('r00_c08_concrete_2:') for key in row['route_hits']) for row in hits)
    screens = {}
    for name, metrics in data['surveys'].items():
        with np.load(out/f'{way}-{name}.npz') as points:
            observed = points['points'][:,2]
            route, terrain, station = (points[key] for key in ('route', 'ground', 'station'))
        visible = np.maximum(route, terrain)
        buried = terrain > route + .02
        screened = np.where(buried, route, visible)
        bands = {}
        for start in range(0, int(station.max())+1, 2):
            mask = buried & (station >= start) & (station < start+2)
            if mask.any():
                bands[str(start)] = {
                    'buried_matched_returns': int(mask.sum()),
                    'reveal_minus_v19_mae_m': float(np.mean(abs(screened[mask]-observed[mask])
                                                           -abs(visible[mask]-observed[mask]))),
                }
        screens[name] = {
            'idealized_reveal_mae_m': float(np.mean(abs(screened-observed))),
            'by_2m_station_start': bands,
        }
    evidence[way] = {
        'centerline_stations': data['positions'],
        'buried_over_2cm': len(hits),
        'burial_min_max_m': [min(row['ground_m']-row['route_m'] for row in hits),
                             max(row['ground_m']-row['route_m'] for row in hits)],
        'v19_generator_count_inferred_from_length': data['estimated_baseline_step_count'],
        'measurements': data['surveys'],
        'counterfactual_reveal_screen': screens,
    }
receipt = {
    'status': 'candidate_hold',
    'merge_eligible': False,
    'tile': 'r00_c08',
    'ways': list(results),
    'baseline_sha256': expected,
    'merge_spec': {'key':'174-foothill-pool-approach-hold', 'baseline':str(baseline),
                   'patch':str(patch), 'patch_sha256':expected, 'nodes':r'(?!)'},
    'packed_readback': {
        'byte_identical_to_screened_v19': True,
        'changed_nodes': [], 'changed_placements': [],
        'untouched_route_and_terrain_geometry': 'Full packed-file SHA-256 equality',
        'station_details': str(out/'survey-readback.json'),
        'burial_cause': 'Every flagged centerline station hit r00_c08_concrete_2 below r00_c08_ground. No other route mesh hit a flagged station.',
    },
    'before': evidence,
    'after': {way: {'centerline_stations': record['centerline_stations'],
                    'buried_over_2cm': record['buried_over_2cm'],
                    'measurements': record['measurements']}
              for way,record in evidence.items()},
    'decisions': {
        'w25947073': 'Hold terrain clearance. On buried matched returns, the 2021 data prefers paving and the 2018 data prefers terrain. The epochs also disagree at several station bands.',
        'w25947076': 'Hold whole-flight clearance. Both epochs favor exposing paving at 6 m and 30–38 m, but favor V19 terrain in the 12–18 m and 22–26 m bands with overlapping coverage. The survey screen measures the core, so the lateral boundary and transitions at switchbacks were not verified. Prioritize a survey of the stair edges and landings near 30–38 m.',
    },
    'sources': {
        'map': ['https://www.openstreetmap.org/way/25947073', 'https://www.openstreetmap.org/way/25947076'],
        'primary_2021': 'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json',
        'independent_2018': 'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json',
        'manifest': str(root/'Rebuilt/geometry/manifest.json'),
        'v19_route_audit': str(audit_path),
    },
    'limitations': [
        'Class-2 non-withheld returns were matched to packed surfaces at native XY within the centerline core. They do not identify individual treads or define retaining edges.',
        'The idealized reveal substitutes the route height only where the terrain is more than 2 cm above it. It is a survey comparison, not an authored terrain cut.',
        'Studio runtime was not exercised.',
    ],
}
(out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(patch.name, sha(patch))
for way, record in evidence.items():
    print(way, record['buried_over_2cm'], record['burial_min_max_m'],
          {name: v['idealized_reveal_mae_m'] for name,v in record['counterfactual_reveal_screen'].items()})
