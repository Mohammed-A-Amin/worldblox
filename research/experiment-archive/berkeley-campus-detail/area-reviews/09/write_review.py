"""Compose the reviewed handoff from the replay, frozen audit, and source receipts."""
from collections import Counter
from probe import ASSIGNMENT, DETAIL, NATIVE, OUT, digest, read
import json

baseline = read(DETAIL/'baseline-audit.json')
replay = read(OUT/'native-probes.json')
trial = read(OUT/'w407995245-stair-trial.json')
catalogue = read(DETAIL/'campus-photo-catalogue-expanded.json')['buildings']
receipt = read(DETAIL/'photo-reference/download-receipt.json')
assert baseline['sha256'] == replay['native_place_sha256'] == trial['native_place_sha256']
ids = ASSIGNMENT['building_ids']
tiles = ASSIGNMENT['tiles']
assert list(replay['tiles']) == tiles
assert trial['tread_count'] == len(trial['treads']) == 12
assert trial['baseline_buried_over_3cm'] > trial['trial_buried_over_3cm'] == 0
assert trial['baseline_pavement_misses'] == 0
assert trial['evaluated_probes'] == 240

photos = {}
for photo in receipt['records']:
    features = set(photo.get('features', ())).intersection(ids)
    if photo['status'] == 'downloaded' and features:
        assert digest(DETAIL/'photo-reference'/photo['file']) == photo['image_sha256']
        for fid in features:
            photos[fid] = photo

roof = {b['id']:b for b in baseline['building_records'] if b['id'] in ids}
assert set(roof) == set(ids)
feature_observations = {
    'w1573505055': dict(
        parent='w1573505055', real_building='Mapped UC Berkeley information kiosk near Springer Gateway',
        observation='The payload contains a 12-triangle shell and zero opening modules. The mapped operator is UC Berkeley. The campus property list names a West Gate Kiosk, but that name was not independently registered to this footprint.',
        sources=['https://www.openstreetmap.org/way/1573505055',
                 'https://facilities.berkeley.edu/operating-units/asset-management']),
    'w24024684': dict(
        parent='w24024684', real_building='Mulford Hall',
        observation='The native payload includes hipped roof and wall finishes plus a mapped-door mesh. The official campus photo shows the long windowed elevation, roof articulation and a mature foreground tree. Berkeley confirms an automatic door at the northwest entrance. The photo does not register the native opening geometry.',
        sources=['https://www.berkeley.edu/map/mulford-hall/',
                 'https://dac.berkeley.edu/wayfinding/campus-buildings/mulford-hall']),
    'w669491486': dict(
        parent='w109187413', real_building='Li Ka Shing Center',
        related_outside_assignment=['w431328514'],
        observation='The frozen map records a building part and the photo catalogue resolves this part to the Li Ka Shing outline. The related generated body w431328514 is assigned to area 05. Area 09 contains the stepped-roof wing, including faces at 80.70 and 95.31 m. The official photo shows glass, tan volumes and projecting canopy members at this site. Prior Li Ka Shing roof experiments support multiple roof layers but do not independently certify this native wall or canopy placement.',
        sources=['https://www.openstreetmap.org/way/669491486',
                 'https://www.openstreetmap.org/way/109187413',
                 'https://www.berkeley.edu/map/li-ka-shing-center/',
                 'https://www.tgp-inc.com/project/li-ka-shing-center/']),
}
for fid, observation in feature_observations.items():
    observation['frozen_audit'] = roof[fid]
    observation['native_visible_mesh_bounds_abs_m'] = {
        k:v for k,v in replay['tiles']['r02_c01']['building_mesh_bounds_abs_m'].items()
        if k.startswith(fid+'_')
    }
    assert observation['native_visible_mesh_bounds_abs_m']
    observation['photo_catalogue'] = {k:catalogue[fid][k] for k in ('parent','candidate_files')}
    if fid in photos:
        observation['official_photo_receipt'] = photos[fid]

tile_observations = {}
for tile_id,v in replay['tiles'].items():
    counts = {}
    for group in ('steps','other_pedestrian_routes'):
        values = [delta for row in v['routes'] if (row['kind']=='steps') == (group=='steps')
                  for delta in row['pavement_minus_terrain_m']]
        counts[group] = Counter('missing' if y is None else 'buried_over_3cm' if y<-.03
                                else 'within_3cm_or_above' for y in values)
    rel = f'Rebuilt/geometry/terrain/{tile_id}.npy'
    candidate = DETAIL/'complete'/rel
    native = NATIVE/rel
    p516_hash = digest(native)
    candidate_hash = digest(candidate) if candidate.exists() else None
    tile_observations[tile_id] = dict(
        centerline_probe_counts=counts,
        missing_route_ids=[r['id'] for r in v['routes'] if None in r['pavement_minus_terrain_m']],
        mapped_entrance_nodes=v['entrance_nodes'],
        terrain_height_range_m=v['terrain_height_range_m'],
        mapped_tree_centers=v['mapped_tree_centers'],
        mapped_tree_center_crown_hits=v['mapped_tree_center_crown_hits'],
        foliage_triangles=v['triangle_counts'].get('foliage',0),
        p516_terrain_post_hash=p516_hash, complete_terrain_post_hash=candidate_hash,
        terrain_posts_equal=p516_hash==candidate_hash,
    )
flight_receipt = read(NATIVE/'Generation evidence.json')['campus_refinement']['ground']['flights']
assert trial['id'] not in {flight['feature'] for flight in flight_receipt}
candidate_places = sorted(str(path.relative_to(DETAIL)) for path in (DETAIL/'complete').glob('Roblox Studio/**/*.rbxlx'))
review = dict(
    area='09', title='Western campus', covered_ids=ids, tile_ids=tiles,
    real_building_groups=feature_observations,
    verified_observations=dict(
        native_build=str(NATIVE), native_place_sha256=replay['native_place_sha256'],
        tile_observations=tile_observations,
        complete_package_paths_observed=candidate_places,
        environment_method='Reopened visible native mesh chunks in assigned tiles only. Sampled 20 candidate stations per pedestrian way and kept stations inside each tile. Compared top pavement category hits against visible ground. Tree hits sample OSM tree points against foliage triangles. These checks measure build geometry and cannot validate accessibility, tree species, crown envelopes, or historical grades.',
        sources=['https://life.berkeley.edu/fave-campus-walking-paths/',
                 'https://www.berkeley.edu/map/springer-gateway/',
                 'https://www.epa.gov/system/files/documents/2024-09/021-project-narrative_508.pdf#page=5'],
    ),
    proposed_changes=[dict(
        id=trial['id'], tile=trial['tile'],
        exact_scope='Replace this single public concrete flight on the Li Ka Shing approach with 12 visible treads on its frozen centerline, tie to the two existing concrete approaches, and lower terrain locally under the flight where required. Re-anchor the mapped handrail to the tread profile. Keep adjacent paths and stairs outside the cut. Apply only after checking this flight on the integrated candidate.',
        why='The baseline stair is buried by up to 0.5705 m at the 240 fixed cross-flight probes. The current campus ground refinement excludes flights with handrails.',
        measured= {k:trial[k] for k in ('evaluated_probes','baseline_buried_over_3cm',
                    'trial_buried_over_3cm','deepest_trial_cut_m','modeled_internal_riser_m',
                    'maximum_trial_support_height_m','verification_scope')},
        sources=trial['sources'],
        physical_stair_dimensions_surveyed=False,
        artifact='w407995245-stair-trial.json',
    )],
    unresolved_gaps=[
        'Integrated candidate final native payload for this flight was not independently decoded here. Matching terrain-post arrays establish only the pre-refinement terrain inputs.',
        'The stair trial is a data handoff. It has no assembled or tile GLB, collision proof, or matched-camera proof. Validate tread side support, rail re-anchoring, paving joins, shoulder transitions and export coverage before accepting it.',
        'The OSM snapshot establishes the stair count, surface and handrail presence. The width, riser profile and rail side still require field or registered-image confirmation.',
        'No assigned building had independent facade measurements in the frozen audit. Mulford northwest entrance placement and threshold continuity, Li Ka Shing canopy and apertures, and kiosk identity and cladding remain unverified.',
        'Three centerline stations on w1382160072 in r02_c02 had no screened pavement-category hit. The mapped surface class and local mesh coverage need a separate check.',
    ],
    evidence_inputs=[
       'baseline-audit.json','campus-photo-catalogue-expanded.json',
       'photo-reference/download-receipt.json','research/TRIALS.md (P309–311)',
       'research/berkeley/p516-review.json',
    ],
    artifact_paths=['review.json','probe.py','native-probes.json','w407995245-stair-trial.json','write_review.py'],
)
(OUT/'review.json').write_text(json.dumps(review,indent=2)+'\n')
print('Verified three assigned IDs, three tiles, two photo hashes, and the 240-probe stair trial.')
