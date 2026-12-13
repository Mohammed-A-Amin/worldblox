from pathlib import Path
import json

ROOT = Path(__file__).parent.resolve()
BASE = ROOT.parents[1] / 'ground-photo-campus-v19-verified'

def load(name):
    return json.loads((ROOT / name).read_text())

def receipt():
    packed = load('packed-probe.json')
    matched = load('matched-probe.json') if (ROOT/'matched-probe.json').exists() else None
    source = BASE/'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
    measures = {
        'centerline_positions': len(packed['station_m']),
        'route_hits': sum(y is not None for y in packed['height_m']['highest_route']),
        'terrain_hits': sum(y is not None for y in packed['height_m']['ground']),
        'buried_over_2cm': packed['buried_over_2cm'],
        'buried_stations_m': [s for s, g, r in zip(packed['station_m'], packed['height_m']['ground'], packed['height_m']['highest_route']) if g-r > .02],
        'maximum_burial_m': round(max(g-r for g,r in zip(packed['height_m']['ground'], packed['height_m']['highest_route'])), 5),
        'inferred_tread_count': packed['step_count'],
    }
    data = {
        'status': 'candidate_hold',
        'way': packed['way'],
        'tile': packed['tile'],
        'baseline_sha256': packed['sha256'],
        'before': measures,
        'after': {**measures, 'disposition': 'Frozen V19; no approved candidate'},
        'survey': {year: {'class_2_returns': stats['returns'], 'comparisons': stats['metrics']} for year,stats in (matched or packed)['survey'].items()},
        'hold_reason': [
            'The route runs through 36.18 m of bent alignment. Pinned OSM gives highway=steps and no count or landing geometry; the generator inferred 100 treads.',
            'All eight burial flags compare terrain with the highest paving across all eligible routes. The identified stair faces supply highest paving at all 18 stations. Other route faces appear at only the 21 m centerline station and are 0.05148 m below the stair there. Packed terrain covers the identified stair at all eight flagged stations.',
            'No 2021 class-2 returns occur in the 20–32 m interval, covering five of the flagged stations. In the 24–26 m bin the seven 2018 returns have median 111.98 m, versus 111.23 m for the packed terrain and 110.88 m for the highest paving. Lowering terrain there would take the top surface farther from the independent returns.',
            'The 2021 survey favors paving overall, but the independent 2018 survey favors the exposed V19 top surface overall. The two surveys do not support a continuous replacement profile or a terrain-only clearance cut along the full stair.',
        ],
        'limitations': ['Ground returns can represent landings or nearby grade within the mapped corridor. They do not establish individual risers, railing clearance, or Roblox avatar traversal.', 'No Studio session was used.'],
        'sources': {
            'map': 'https://www.openstreetmap.org/way/32224819',
            '2021': 'https://www.fisheries.noaa.gov/inport/item/71712/full-list',
            '2018': 'https://www.fisheries.noaa.gov/inport/item/58957',
            'baseline_audit': str(BASE/'V19 Route centerline audit.json'),
            'world_frame': str(BASE/'Rebuilt/geometry/manifest.json'),
            'packed_readback': str(ROOT/'packed-probe.json'),
        },
        'changed_nodes': [],
        'merge_spec': {'key': '182-haas-east-stair', 'baseline': str(source), 'patch': None, 'patch_sha256': None, 'nodes': '(?!)'},
    }
    if matched:
        ids = load('tread-faces.json')['matched_top_faces']
        data['native_tread_match'] = {
            'mesh_nodes': sorted({r[0] for r in ids}),
            'mesh_keys': sorted({r[1] for r in ids}),
            'top_face_matches': len({(r[1],r[2]) for r in ids}),
            'tread_footprints_with_matches': len({r[3] for r in ids}),
            'height_profiles': matched['height_m'],
            'detail': str(ROOT/'matched-probe.json'),
        }
    (ROOT/'receipt.json').write_text(json.dumps(data, indent=2)+'\n')

if __name__ == '__main__':
    receipt()
