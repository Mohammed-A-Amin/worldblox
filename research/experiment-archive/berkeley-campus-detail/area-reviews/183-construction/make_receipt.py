import hashlib
import json
from pathlib import Path

out = Path(__file__).resolve().parent
v19 = out.parents[1] / 'ground-photo-campus-v19-verified'
baseline = next(v19.glob('Roblox Studio/**/*.rbxlx'))
with baseline.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
assert digest == 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
packed = json.loads((out / 'packed-readback.json').read_text())
obs = json.loads((out / 'observations.json').read_text())
audit_path = v19 / 'V19 Route centerline audit.json'
audit = {row['way']: row for row in json.loads(audit_path.read_text())['routes']}
ways = {}
for way, result in packed.items():
    entry = audit[way]
    buried = [r['station_m'] for r in result['centerline'] if r['buried']]
    assert len(buried) == entry['buried_over_2cm']
    ways[way] = {
        'osm': 'https://www.openstreetmap.org/way/' + way[1:],
        'length_m': entry['length_m'],
        'inferred_source_tread_count': obs[way]['source_count'],
        'packed_intervals_matching_strict_footprint_test': result['packed_tread_intervals'],
        'cause_at_buried_stations': 'Packed terrain lies above existing tread. No separate route surface intersects these sampled positions.',
        'audit_before': {'buried': len(buried), 'stations': entry['positions'], 'buried_stations_m': buried},
        'actual_after': {'buried': len(buried), 'stations': entry['positions'], 'geometry_changes': 0},
        'surveys_all_core_returns': obs[way]['surveys'],
        'surveys_at_buried_treads': result['matched'],
    }
receipt = {
    'status': 'candidate_hold',
    'tile': 'r00_c05',
    'baseline': str(baseline),
    'base_sha256': digest,
    'merge_spec': None,
    'candidate': 'Localized clearance to expose the existing concrete treads at confirmed buried stations.',
    'decision': 'Hold terrain clearance. The 2021 terrain-to-tread comparison supports a clearance trial, but 2018 has no class-2 core returns for w263562055. For w1377317325 only three 2018 returns would change in the trial, all at or before station 8.003 m, and their mean absolute error changes by only 5 mm. There are no 2018 core returns at the lower buried stations (11 m and 13 m).',
    'packed_mesh': {'key': 'mesh_01268', 'node': 'r00_c05_concrete_2'},
    'ways': ways,
    'changed_nodes': [],
    'changed_placements': [],
    'evidence': {
        'audit': str(audit_path),
        'world_frame': str(v19 / 'Rebuilt/geometry/manifest.json'),
        'packed_readback': str(out / 'packed-readback.json'),
        'surveys': {
            name: f'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{name}/ept.json'
            for name in next(iter(ways.values()))['surveys_all_core_returns']
        },
    },
    'limitations': [
        'Class-2 airborne returns within the central 70% of each mapped stair width. Uneven coverage and acquisition differences limit tread and landing reconstruction.',
        'Exposed-tread trial compares the packed intersection heights at original survey points. It is a numerical counterfactual without terrain repacking or a new place file.',
        'Modeled tread counts are inferred from generated geometry. Current physical riser counts and entrance thresholds were not independently measured.',
    ],
}
(out / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
