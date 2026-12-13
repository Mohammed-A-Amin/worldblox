"""Assemble the area inventory and ground/canopy checks from pinned local inputs."""
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path
import json
import re

import numpy as np
import trimesh

from check_rsf import OUT, ROOT, packed_positions, read
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

DETAIL = OUT.parents[1]
SOURCES = ROOT / 'Rebuilt/geometry'
MAP = Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
TRIAL = Path('research/transfer/entrance-relief/rsf-gallery-walk-grade.json')
HAAS = Path('research/transfer/walkway-obstructions/haas-path-evidence.json')
GROUPS = {
    'David Brower Center and Oxford Plaza shared development': {
        'Brower outline and named parts': ['r6632461.0', 'r6632465', 'r6632466'],
        'Unnamed shared-development parts, mapped parent w1410826283': ['r6632463', 'r6632464'],
    },
    'Gaia Building': ['r6632462'],
    'Unnamed kiosk': ['w1377139715'],
    '2134 Allston Way and mapped roof part': ['w376127948.0', 'w1389946257'],
    '2128–2130 Center Street': ['w31780609'],
    'Oxford Hall': ['w37060577'],
    'Magnes Collection of Jewish Art and Life': ['w37060579'],
    'Allston Place': ['w37060599'],
    'Hellman Tennis Center grandstand': ['w1068362916'],
    'Edwards Stadium bleachers': ['w109189909', 'w109189912'],
    'Evans Diamond bleachers and adjacent unnamed building': ['w109189907', 'w109189911'],
    'Hazardous Materials Facility': ['w28134907'],
    'Unnamed sports-area outbuilding, owner unresolved': ['w822311894'],
    'Unnamed elevated cooling equipment, host unresolved': ['w1228693172'],
    'Haas Pavilion': ['w24025440'],
    '2176 Kittredge Street': ['r21240821'],
    'Longfellow Building': ['w37060630'],
    '2117–2119 Kittredge Street': ['w43178178'],
    "Saint Mark's Episcopal Church": ['w233937592'],
    '2334–2340 Bancroft Way residential building': ['w233937593'],
    'Recreational Sports Facility': ['w24025442'],
    'Kleeberger Field House': ['w24025443'],
}


def main():
    assignment = next(x for x in read(DETAIL / 'area-reviews/assignments.json') if x['id'] == '17')
    ids = assignment['building_ids']
    tiles = assignment['tiles']
    grouped = [fid for group in GROUPS.values()
               for fid in (sum(group.values(), []) if isinstance(group, dict) else group)]
    assert Counter(grouped) == Counter(ids)

    audit = read(DETAIL / 'baseline-audit.json')
    records = {r['id']: r for r in audit['building_records']}
    catalogue = read(DETAIL / 'campus-photo-catalogue-expanded.json')['buildings']
    photos = read(DETAIL / 'photo-reference/download-receipt.json')['records']
    place = next(ROOT.glob('Roblox Studio/**/*.rbxlx'))
    with place.open('rb') as stream:
        assert file_digest(stream, 'sha256').hexdigest() == audit['sha256']
    native = read(place.with_name('conversion.json'))
    manifest = read(SOURCES / 'manifest.json')
    integrated = DETAIL / 'complete/Rebuilt/geometry'
    complete = read(integrated / 'manifest.json')
    local_owner = {r['id']: r['owner'] for r in manifest['features']}
    complete_owner = {r['id']: r['owner'] for r in complete['features']}
    nodes = {}
    for fid in ids:
        pattern = re.compile(r'_(' + re.escape(fid) + r')_')
        matches = [m['node'] for m in native['meshes'] if pattern.search(m['node'])]
        assert matches and local_owner[fid] == records[fid]['tile']
        nodes[fid] = matches

    map_hash = sha256(MAP.read_bytes()).hexdigest()
    assert map_hash in read(SOURCES / 'sources.json')['map']['responses_sha256'].values()
    osm = read(MAP)['elements']
    grid = Grid(manifest['bounds_wsen'], manifest['tile_size_m'])
    tile_bounds = {x['id']: x['bounds_east_south_m'] for x in manifest['tiles']}
    points = {x['id']: x for x in osm if x['type'] == 'node'}
    ground = {t: np.load(SOURCES / f'terrain/{t}.npy') for t in tiles}
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    surroundings = {}
    for tile in tiles:
        west, north, east, south = tile_bounds[tile]
        def in_tile(node):
            x, z = grid.project(node['lon'], node['lat'])
            return west <= x < east and north <= z < south

        tile_points = {i for i, node in points.items() if in_tile(node)}
        trees = [points[i] for i in tile_points if points[i].get('tags', {}).get('natural') == 'tree']
        doors = [i for i in tile_points if 'entrance' in points[i].get('tags', {})]
        routes = [w for w in osm if w['type'] == 'way' and w.get('tags', {}).get('highway')
                  in {'footway', 'path', 'pedestrian', 'steps'} and tile_points.intersection(w['nodes'])]
        local = [m for m in native['meshes'] if m['node'].startswith(tile + '_')]
        canopy = [m for m in local if m['node'].startswith(tile + '_foliage_')]
        tree_xy = [grid.project(n['lon'], n['lat']) for n in trees]
        canopy_hits = np.zeros(len(trees), dtype=bool)
        for m in canopy:
            if not tree_xy:
                break
            position, _ = packed_positions(place, m)
            verts = ((position.astype(float) + m['center']) * native['metersPerStud'] + origin).reshape(-1, 3)
            mesh = trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1, 3), process=False)
            canopy_hits |= np.isfinite(mesh_heights(mesh, np.asarray(tree_xy)))
        surface_kinds = {'concrete', 'asphalt', 'pavers', 'brick', 'gravel', 'wood'}
        surroundings[tile] = {
            'osm_tree_nodes': len(trees), 'mapped_tree_centers_hit_by_same_tile_foliage': int(canopy_hits.sum()),
            'native_foliage_chunks': len(canopy),
            'osm_entrance_nodes': len(doors), 'osm_pedestrian_ways_with_a_node_in_tile': len(routes),
            'osm_steps_way_ids': [f"w{x['id']}" for x in routes if x['tags']['highway'] == 'steps'],
            'native_mapped_door_chunks': sum('_mapped_doors' in m['node'] for m in local),
            'native_walkable_paving_chunks': Counter(m['node'].split('_')[2] for m in local
                if m['walkable'] and m['node'].split('_')[2] in surface_kinds),
            'baseline_ground_range_m': [float(ground[tile].min()), float(ground[tile].max())],
            'max_abs_integrated_terrain_delta_m': float(np.max(np.abs(ground[tile] - np.load(integrated / f'terrain/{tile}.npy')))),
        }
    seams = []
    for tile in tiles:
        row, col = (int(x[1:]) for x in tile.split('_'))
        for other, side in [(f'r{row:02}_c{col+1:02}', 'east'), (f'r{row+1:02}_c{col:02}', 'south')]:
            if other in ground:
                a, b = (ground[tile][:, -1], ground[other][:, 0]) if side == 'east' else (ground[tile][-1, :], ground[other][0, :])
                seams.append({'tiles': [tile, other], 'posts': len(a), 'max_abs_delta_m': float(np.max(np.abs(a-b)))})
    source_photo = {}
    for p in photos:
        if p.get('status') == 'downloaded' and set(ids).intersection(p['features']):
            assert sha256((DETAIL/'photo-reference'/p['file']).read_bytes()).hexdigest() == p['image_sha256']
            source_photo[p['url']] = p
    roof = read(HAAS)
    rsf = read(OUT / 'rsf-gallery-collision.json')
    result = {
        'area_id': '17', 'area': 'Southwest and Haas Pavilion', 'covered_ids': ids, 'tile_ids': tiles,
        'building_groups': GROUPS,
        'building_observations': [{
            **records[fid], 'native_node_names': nodes[fid], 'integrated_manifest_owner': complete_owner.get(fid),
            'osm_parent_as_recorded': catalogue.get(fid, {}).get('parent'),
            'catalogue_candidate_file_count': len(catalogue.get(fid, {}).get('candidate_files', [])),
            'catalogue_screened_camera_count': len(catalogue.get(fid, {}).get('camera_screened_stations', [])),
        } for fid in ids],
        'verified_observations': {
            'source_baseline_sha256': audit['sha256'], 'osm_map_snapshot_sha256': map_hash,
            'coverage': 'All assigned IDs have exact P516 mesh names and frozen audit records. Building-level audit values are transcribed; only the selected RSF collision blob and the foliage blobs in tiles with mapped tree centers were decoded.',
            'grouping_basis': 'Use mapped footprint identity and parts, with recreation grounds as site groups. Shared boundary ways tie the two unnamed multipolygons to the Brower/Oxford development; the frozen parent remains w1410826283. Kleeberger has its own footprint within the RSF complex.',
            'brower_reference': 'https://browercenter.org/news/the-david-brower-center-and-oxford-plaza/',
            'surroundings_by_tile': surroundings, 'internal_terrain_seams': seams,
            'surroundings_method': 'Pinned OSM node counts and routes with at least one vertex in each tile. Foliage is a vertical mesh hit at mapped tree XY in its owning tile only. A miss can be a tile-edge crown or absent geometry. Native counts describe chunks, not distinct objects. Terrain checks only the sampled ground lattice.',
            'official_download_receipts': list(source_photo.values()),
            'visual_review': [
                {'url': 'https://www.berkeley.edu/wp-content/uploads/2024/04/haaspav.jpg',
                 'observation': 'Street-side facade shows vertical openings, a stacked exposed stair at the corner and street trees. This camera does not locate the mapped intersecting footway vertically.'},
                {'url': 'https://www.berkeley.edu/wp-content/uploads/2024/04/rsf.jpg',
                 'observation': 'Oblique exterior shows broad recessed wall bays and a prominent exposed corner stair with landing. This photo alone does not register the 68 m gallery route or measure pier sections.'},
            ],
            'haas_historic_route_screen': {
                'way': roof['way'], 'stations': len(roof['stations_m']), 'screen_source': str(HAAS),
                'near_top_and_ground_by_flight': {f: [sum(r['near_top'] > 0 for r in rows), sum(r['near_ground'] > 0 for r in rows)]
                                                   for f, rows in roof['flights'].items()},
            },
        },
        'proposed_changes': [{
            'id': 'area17-rsf-w24025442-gallery', 'building_id': rsf['feature_id'], 'tile_id': rsf['tile_id'],
            'way_id': rsf['way_id'],
            'exact_scope': 'Apply the measured 68.31 m exterior gallery subtraction along w1345304265 to RSF host w24025442 only. The GLB is a P516 collision-proxy replacement candidate. Reapply its profile to the current visible wall shell and evaluate overlapping finish, facade modules and paving before integration. Preserve the separate roof finish.',
            'source_links': [
                'https://www.openstreetmap.org/way/1345304265',
                'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json',
                'https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json',
                'https://recwell.berkeley.edu/facilities/recreational-sports-facility-rsf/',
            ],
            'local_ledger': str(TRIAL), 'prior_independent_2018_check': read(TRIAL)['comparisons']['campus-rsf-gallery'],
            'current_p516_a_b': rsf['probes'], 'candidate_glb': rsf['artifact'],
            'candidate_receipt': 'rsf-gallery-collision.json',
            'integration_status': 'Standalone reopened collision candidate. Repack through the native collision pipeline and verify its collision approximation preserves the void. Check the integrated visual wall, roof, openings and stair transitions before promotion.',
        }],
        'unresolved_gaps': [
            'The historically graded west approach has a large step-to-grade discontinuity. Individual shaft sections have zero independent older-flight hits. The current replay checks the RSF proxy only, so it cannot establish full walkability, visual occlusion or collision with other chunks.',
            'Haas w1367998729 has no level/covered tag. Historic ground-level support is absent under the sampled section. Terrace, external stairs and accessible entrance require a registered view or survey.',
            'All four mapped tree centers hit foliage. The official Haas photo shows street trees, while P516 emits no foliage chunk in Haas owner tile r04_c02. The dated view needs registration and a cross-tile canopy check before placing individual trees. Exact stair risers, handrail alignments, entrances and path continuity are unresolved outside the quantified RSF proxy screen.',
            'Independent facade coverage and photo station registration remain sparse. The Magnes catalogue candidate list includes collection artwork; the UC Berkeley exterior image is the appropriate visual lead. Historic Magnes apron research lacks observed near-grade points in the added strip.',
            'Integrated candidate geometry manifest and area terrain were checked. Its native place and assembled rendering were not evaluated in this pass.',
        ],
        'artifact_paths': ['check_rsf.py', 'write_review.py', 'rsf-gallery-collision.glb', 'rsf-gallery-collision.json', 'PLAN.md'],
    }
    (OUT / 'review.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
