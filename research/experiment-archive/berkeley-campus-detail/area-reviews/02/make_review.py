"""Assemble the North Gate review from the frozen audit and local source records."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString, Point, box

from check_crosswalk import OUT, SOURCE, digest, read
from worldblox.grid import Grid
import json

DETAIL = OUT.parents[1]
BASE = Path('build/berkeley-native-p516')
COMPLETE = DETAIL / 'complete' / 'Rebuilt/geometry/manifest.json'
OSM = Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
UNNAMED = {
    'w28997604': 'Unnamed office',
    'w1240919637': 'Unnamed public transport shelter',
    'w184876640': '2511 Hearst Avenue apartments',
    'w220721651': 'Unnamed two-level building',
    'w28997605': 'Unnamed retail building',
    'w28997615': '2503–2509 Hearst Avenue',
    'w28997617': 'Unnamed one-level commercial building',
    'w28997619': '1865–1879 Euclid Avenue apartments',
}


def map_records(grid):
    data = read(OSM)['elements']
    nodes = {entry['id']: entry for entry in data if entry['type'] == 'node'}
    ways = {entry['id']: entry for entry in data if entry['type'] == 'way'}
    relations = {entry['id']: entry for entry in data if entry['type'] == 'relation'}

    def position(node):
        return tuple(float(v) for v in grid.project(node['lon'], node['lat']))

    def way_line(way):
        return LineString([position(nodes[node]) for node in way['nodes']])

    return nodes, ways, relations, position, way_line


def main():
    a = next(a for a in read(OUT.parent / 'assignments.json') if a['id'] == '02')
    tiles, ids = a['tiles'], a['building_ids']
    audit = read(DETAIL / 'baseline-audit.json')
    catalogue = read(DETAIL / 'campus-photo-catalogue-expanded.json')['buildings']
    photos = read(DETAIL / 'photo-reference/download-receipt.json')['records']
    evidence = read(BASE / 'Generation evidence.json')
    sources = read(BASE / 'Rebuilt/geometry/sources.json')
    manifest = read(BASE / 'Rebuilt/geometry/manifest.json')
    place_dir = BASE / 'Roblox Studio/Campus'
    native = read(place_dir / 'conversion.json')
    mesh_counts = Counter(m['node'].split('_')[2] for m in native['meshes']
                          if m['node'].startswith(tuple(t + '_' for t in tiles)))
    entries = {r['id']: r for r in audit['building_records'] if r['id'] in ids}
    assert set(entries) == set(ids)
    grid = Grid(manifest['bounds_wsen'], manifest['tile_size_m'])
    nodes, ways, relations, position, way_line = map_records(grid)
    map_hash = digest(OSM)
    assert map_hash in sources['map']['responses_sha256'].values()
    groups = defaultdict(list)
    observations = []
    for bid in ids:
        row, cat = entries[bid], catalogue[bid]
        name = row['name'] or UNNAMED[bid]
        table = ways if bid.startswith('w') else relations
        obj = table[int(bid[1:])]
        groups[name].append(bid)
        refs = []
        for photo in photos:
            if bid not in photo['features']:
                continue
            path = DETAIL / 'photo-reference' / photo['file']
            assert digest(path) == photo['image_sha256']
            refs.append({'path': str(path.relative_to(Path.cwd())), 'url': photo['url'],
                         'sha256': photo['image_sha256']})
        assert row['native_shell_nodes'] == mesh_counts[bid]
        obs = {'id': bid, 'group': name, 'tile': row['tile'],
               'osm': f'https://www.openstreetmap.org/{obj["type"]}/{obj["id"]}',
               'osm_tags': obj.get('tags', {}),
               'catalogue_parent': cat['parent'],
               'native_shell_chunks': mesh_counts[bid],
               'procedural_modules': row['procedural_modules'],
               'independent_facade_faces': row['independent_facade_faces'],
               'historic_roof_comparison': row.get('historic_roof_comparison'),
               'roof_methods': row.get('roof_methods', []),
               'official_photo_receipts': refs,
               'commons_photo_leads': cat['candidate_files']}
        if bid.startswith('r'):
            obs['mapped_member_ways'] = [m for m in obj['members'] if m['type'] == 'way']
        observations.append(obs)

    grounds = []
    for tile in manifest['tiles']:
        tid = tile['id']
        if tid not in tiles:
            continue
        west, north, east, south = tile['bounds_east_south_m']
        region = box(west, north, east, south)
        map_counts = Counter()
        step_ids = []
        for node in nodes.values():
            tags = node.get('tags', {})
            labels = {'mapped_tree_nodes': tags.get('natural') == 'tree',
                      'mapped_entrance_nodes': 'entrance' in tags,
                      'mapped_crossing_nodes': tags.get('highway') == 'crossing'}
            if any(labels.values()):
                x, z = position(node)
                if west <= x < east and north <= z < south:
                    map_counts.update(key for key, active in labels.items() if active)
        for way in ways.values():
            tags = way.get('tags', {})
            highway = tags.get('highway')
            grove = tags.get('natural') == 'wood' or tags.get('landuse') == 'forest'
            if highway not in ('footway', 'path', 'pedestrian', 'steps') and not grove:
                continue
            if not region.intersects(way_line(way)):
                continue
            map_counts['wooded_outlines_intersecting_tile' if grove else f'{highway}_ways_intersecting_tile'] += 1
            if highway == 'steps':
                step_ids.append(f'w{way["id"]}')
        chunks = Counter(m['node'].split('_')[2] for m in native['meshes']
                         if m['node'].startswith(tid + '_') and not m.get('collisionProxy'))
        terrain = np.load(BASE / f'Rebuilt/geometry/terrain/{tid}.npy')
        grounds.append({
            'tile': tid, 'map_feature_counts': dict(map_counts), 'stair_ids': sorted(step_ids),
            'native_visual_chunks_by_ground_or_scenery_layer': {k: v for k, v in chunks.items()
                if k in ('ground', 'asphalt', 'concrete', 'pavers', 'paint', 'foliage', 'bark', 'grass', 'gravel', 'wall', 'water')},
            'terrain_posts': list(terrain.shape), 'terrain_range_in_stored_m': [
                float(np.nanmin(terrain)), float(np.nanmax(terrain))],
            'native_stair_fit_receipts': [r for r in evidence['campus_refinement']['ground']['flights']
                                          if r['tile'] == tid],
        })
    before = read(OUT / 'p516-crosswalk-check.json')
    choice = read(OUT / sys.argv[1]) if len(sys.argv) > 1 else before
    candidates = [r for r in choice['checks'] if r['state'] == 'candidate']
    indices = [r['outline_index'] for r in candidates]
    outlines = read(SOURCE)
    earlier_path = SOURCE.with_name('earlier-paint.json')
    earlier = read(earlier_path)
    assert len(earlier) == len(outlines)
    matching_native = choice is not before
    integrated = None
    if COMPLETE.is_file():
        integrated_manifest = read(COMPLETE)
        integrated = {
            'sha256': digest(COMPLETE),
            'assigned_feature_owners': {r['id']: r['owner'] for r in integrated_manifest['features']
                                        if r['id'] in ids},
            'tile_records': [t for t in integrated_manifest['tiles'] if t['id'] in tiles],
        }
    result = {
        'area_id': '02', 'covered_ids': ids, 'tile_ids': tiles,
        'source_snapshot': {
            'p516_place_sha256': before['place_sha256'],
            'frozen_audit_sha256': digest(DETAIL / 'baseline-audit.json'),
            'map_cache_sha256': map_hash,
            'native_complete_checked': matching_native,
            'integrated_geometry_manifest': integrated,
        },
        'building_groups': dict(groups), 'verified_observations': observations,
        'grouping_notes': [
            'Cory Hall member ways are constituent outlines of relation r18935. The parent is the assigned rendered feature.',
            'The eight unnamed mapped structures have self IDs in the resolved catalogue. Their labels are from mapped tags and addresses, with no inferred attachment to a named building.',
            'Roof errors are frozen historic-flight comparisons, with potential vintage mismatches, especially Grimes.',
            'Official receipt hashes were independently checked. Unregistered images are visual leads only.',
        ],
        'ground_observations': grounds,
        'photo_observations': [
            {'id': 'w24024353', 'image': '5a0412bce2451ad0.jpg',
             'observation': 'The centered portico has three tall arched openings above a raised approach.'},
            {'id': 'w25079275', 'image': '83d89c9ef0e56004.jpg',
             'observation': 'The current exterior photo shows the overhanging roof canopy, two glazed pavilion levels, and stepped and ramped approaches beside Evans.'},
        ],
        'proposed_changes': [{
            'id': 'r00_c04_survey_crosswalk', 'tile_id': 'r00_c04',
            'scope': 'Visual paint rectangles only, at the east and west Hearst Avenue crossing legs near Euclid. Use the artifact on the checked native snapshot and rerun the probes for any different surface.',
            'source_links': [
                'https://ce.berkeley.edu/about/visitors',
                'https://journalism.berkeley.edu/people-resources/contact/map-directions/',
                'https://www.usgs.gov/3d-elevation-program',
            ],
            'source_notes': '2021 Alameda County near-ground LiDAR intensity rectangles from the P280 ledger. UC Berkeley pages establish the North Gate location. The trial ledger reports sparse earlier-flight corroboration on four of 33 outlines.',
            'source_path': str(SOURCE), 'source_sha256': choice['source_sha256'],
            'evidence_ledger': 'research/transfer/north-wall/README.md#p278280--crosswalk-controls-and-geometry',
            'artifact_path': choice['artifact'],
            'checked_place_sha256': choice['place_sha256'],
            'outline_indices_zero_based': indices,
            'earlier_flight_receipt': {'path': str(earlier_path), 'sha256': digest(earlier_path)},
            'candidate_outlines_corroborated_by_earlier_flight': {
                i: earlier[i] for i in indices if earlier[i]['paired_median_contrast'] is not None
            },
            'outline_centers_lon_lat': [list(map(float, grid.lonlat(*outlines[i]['center']))) for i in indices],
            'transform': choice['transform'],
            'verification': {
                'screened_outlines': len(choice['checks']),
                'results': dict(Counter(r['state'] for r in choice['checks'])),
                'paint_hits_before_at_candidate_probes': sum(r['paint_hits'] for r in candidates),
                'existing_paint_overlap_m2': sum(r['existing_paint_overlap_m2'] for r in candidates),
                'surface_hits_after_reopen_at_candidate_probes': sum(r['probe_count'] for r in candidates),
                'clearance_range_m': [min(r['reopened_clearance_m'][0] for r in candidates),
                                      max(r['reopened_clearance_m'][1] for r in candidates)] if candidates else None,
            },
            'artifact_sha256': choice['artifact_sha256'],
        }],
        'unresolved_gaps': [
            'Twelve P516 survey outlines have incomplete modeled asphalt at sampled points. The paint artifact does not reconstruct the intersection or fix its pavement.',
            'Current paint condition, curb ramps, continuous pedestrian routes, crown placement, and entrance threshold heights lack a contemporary area-wide field or matched-camera check.',
            'Grimes Engineering Center has a post-survey two-story glass and steel pavilion documented by Berkeley Engineering. Current geometry needs registered controls before a shell replacement. https://engineering.berkeley.edu/timeline/grimes-engineering-center-opens/',
            'North Gate Hall studio-window work has unresolved absolute attachment depth in the ledger. https://npgallery.nps.gov/NRHP/GetAsset/f57a5eaf-5772-449f-8f05-0252c204b52c#page=5',
        ] + ([] if matching_native else ['The integrated complete manifest contains all 21 assigned IDs. Its native place was still compiling when the paint check ran.']),
        'artifact_paths': [str(p.relative_to(Path.cwd())) for p in sorted(OUT.iterdir())
                           if p.suffix in ('.py', '.glb') or p.name.endswith('-check.json')],
    }
    (OUT / 'review.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
