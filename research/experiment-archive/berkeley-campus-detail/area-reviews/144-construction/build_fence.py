"""Add one surveyed roof fence and verify its native transfer offline."""
from copy import deepcopy
from hashlib import file_digest
import json
from pathlib import Path
from subprocess import run
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns, once, read, virtual_blobs
from merge_checked_native import (
    additions, field, folder_body, group_bytes, open_mapping, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node

OUT = Path(__file__).resolve().parent
DETAIL = OUT.parents[1]
BASE = DETAIL / 'ground-photo-campus-v16-verified'
ARCHIVE = DETAIL.parent / 'wall-observability'
FEATURE = 'w1013176600'
EDGE = FEATURE + '-e0007'
HOST = 'r02_c08_w1013176600_0_0_0_building'
NODE = HOST + '-northwest-roof-field-fence'
SCALE = .28
START, END = 2.5, 49.5
DECK = 124.12999725341797
TOP = 132.85
TILE = 'r02_c08'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def columns(mapping, row):
    holder = ET.Element('Geometry')
    holder.append(ET.fromstring(group_bytes(mapping, 'Geometry', row['key'])))
    return geometry_columns(row, virtual_blobs(holder)[row['key']])


def survey():
    samples = {}
    for source in ('primary_lidar', 'evaluation_only_lidar'):
        with np.load(ARCHIVE / f'{source}.npz', allow_pickle=False) as store:
            points = store[EDGE]
        keep = ((points[:, 0] >= START) & (points[:, 0] <= END)
                & (points[:, 1] > -1.50) & (points[:, 1] < -.55)
                & (points[:, 2] >= 126) & (points[:, 2] < 133.4))
        samples[source] = points[keep]
    primary = samples['primary_lidar']
    # Fit to station-bin medians so variable return density does not bias the ends.
    midpoints = np.arange(4, 49, 3)
    medians = [np.median(primary[abs(primary[:, 0] - station) <= 1.5, 1])
               for station in midpoints]
    slope, intercept = np.polyfit(midpoints, medians, 1)
    checks = {}
    for source, points in samples.items():
        residual = points[:, 1] - (intercept + slope * points[:, 0])
        checks[source] = {
            'plane_returns': len(points),
            'median_signed_plane_residual_m': float(np.median(residual)),
            'p90_absolute_plane_residual_m': float(np.quantile(abs(residual), .9)),
            'p98_elevation_m': float(np.quantile(points[:, 2], .98)),
        }
        assert checks[source]['p90_absolute_plane_residual_m'] < .27
        assert abs(checks[source]['p98_elevation_m'] - TOP) < .4
    return slope, intercept, checks


def make_fence(transform, stations):
    pieces = []
    frame = (65, 69, 62, 255)
    mesh_color = (73, 77, 70, 255)
    plate = (91, 93, 83, 255)

    def solid(a, b, low, high, rear, front, color):
        part = trimesh.creation.box()
        vertices = part.vertices
        local = np.column_stack((np.where(vertices[:, 0] < 0, a, b),
                                 np.where(vertices[:, 1] < 0, low, high),
                                 np.where(vertices[:, 2] < 0, rear, front)))
        part.vertices = transform(local)
        part.invert()  # Station/up/outward is a reflected frame at this roof edge.
        part.visual.vertex_colors = color
        pieces.append(part)

    for station in stations:
        solid(station-.058, station+.058, DECK-.06, TOP+.045, -.058, .058, frame)
        solid(station-.128, station+.128, DECK-.025, DECK+.031, -.128, .128, plate)
    for level, thickness in ((DECK+.13, .042), (127.18, .054), (TOP, .065)):
        solid(START, END, level-thickness/2, level+thickness/2, -.028, .028, frame)

    # Thin double-sided ribbons approximate the open field screening at walking distance.
    vertices = []
    faces = []

    def ribbon(a, b, low, high, offset):
        index = len(vertices)
        vertices.extend(((a, low, offset), (b, low, offset),
                         (b, high, offset), (a, high, offset)))
        faces.extend(((index, index+1, index+2), (index, index+2, index+3)))

    for a, b in zip(stations[:-1], stations[1:]):
        for low, high, spacing, width in ((DECK+.13, 127.18, .145, .006),
                                          (127.18, TOP, .32, .005)):
            verticals = np.linspace(a, b, int(np.ceil((b-a)/spacing))+1)[1:-1]
            horizontals = np.linspace(low, high, int(np.ceil((high-low)/spacing))+1)[1:-1]
            for station in verticals:
                ribbon(station-width/2, station+width/2, low, high, .006)
            for level in horizontals:
                ribbon(a, b, level-width/2, level+width/2, .009)
    mesh = trimesh.Trimesh(vertices=transform(np.asarray(vertices)), faces=faces, process=False)
    mesh.visual.vertex_colors = mesh_color
    return trimesh.util.concatenate([*pieces, mesh])


def verify_support(mapping, rows, origin, feet):
    results = {}
    for name in (HOST+'-roof-finish', 'Collision-'+HOST):
        row = rows[name]
        corners = (columns(mapping, row)[0] + row['center']) * SCALE + origin
        shell = trimesh.Trimesh(vertices=corners.reshape(-1, 3),
                                faces=np.arange(corners.size//3).reshape(-1, 3), process=False)
        hits, hit_ids, _ = shell.ray.intersects_location(
            feet + [0, .5, 0], np.tile([0, -1, 0], (len(feet), 1)), multiple_hits=False)
        assert len(hit_ids) == len(feet)
        error = float(np.max(abs(hits[:, 1] - DECK)))
        assert error < .024
        results[name] = {'footprint_ray_hits': len(hit_ids), 'max_surface_delta_m': error}
    return results


def verify_bytes(base, candidate, edits):
    before, after = 0, 0
    for start, stop, payload in [*sorted(edits), (len(base), len(base), b'')]:
        unchanged = start - before
        for offset in range(0, unchanged, 4 << 20):
            count = min(4 << 20, unchanged - offset)
            assert base[before+offset:before+offset+count] == candidate[after+offset:after+offset+count]
        after += unchanged
        assert candidate[after:after+len(payload)] == payload
        before, after = stop, after + len(payload)
    assert after == len(candidate)


def build():
    base_path = once(BASE)
    candidate_path = OUT / 'Stadium Parking Garage - Northwest Roof Fence.rbxlx'
    source_manifest = read(BASE / 'Rebuilt/geometry/manifest.json')
    origin = np.asarray(source_manifest['assembled_origin_east_up_south_m'])
    edge = read(ARCHIVE/'edges.json')['features'][EDGE]
    start, axis, outward = map(np.asarray, (edge['start'], edge['axis'], edge['outward']))
    assert np.linalg.det(np.column_stack((axis, outward))) < 0
    slope, intercept, survey_checks = survey()

    def world(local):
        station, elevation, depth = local.T
        horizontal = (start + station[:, None]*axis
                      + (depth + intercept + slope*station)[:, None]*outward)
        return np.column_stack((horizontal[:, 0], elevation, horizontal[:, 1]))

    stations = np.linspace(START, END, 17)
    feet = world(np.asarray([(s+ds, DECK, offset) for s in stations
                             for ds, offset in ((0, 0), (-.125, -.125), (.125, -.125),
                                                (-.125, .125), (.125, .125))]))
    mesh = make_fence(lambda local: world(local)-origin, stations)
    assert float(mesh.area_faces.min()) > 0
    scope = {'nodes': '^'+NODE+'$', 'key': '144-stadium-garage'}
    try:
        with open_mapping(base_path) as base:
            lo, hi, original = field(base, 'manifest')
            assert original['metersPerStud'] == SCALE
            assert read(base_path.with_name('conversion.json')) == {'place': base_path.name, **original}
            rows = {row['node']: row for row in original['meshes'] if FEATURE in row['node']}
            assert NODE not in rows
            support = verify_support(base, rows, origin, feet)
            arrays = ET.Element('Geometry')
            metadata = deepcopy(original)
            extents = pack_node(np.eye(4), mesh, {'vertex_colors': mesh.visual.vertex_colors},
                                np.zeros(3), SCALE, arrays, ET.Element('Images'), metadata, NODE, TILE)
            entries = metadata['meshes'][len(original['meshes']):]
            assert len(entries) == len(arrays) == len(extents) == 1
            entry = entries[0]
            assert entry['key'] not in {row['key'] for row in original['meshes']}
            assert not entry['maps'] and not entry.get('collisionProxy')
            entry.update(walkable=False, doubleSided=True)
            metadata['triangles'] = sum(row['faces'] for row in metadata['meshes'])
            assert np.all(extents[0][0] >= original['bounds'][0])
            assert np.all(extents[0][1] <= original['bounds'][1])
            geometry_start = folder_body(base, 'Geometry')
            edits = [(lo, hi, serialized(metadata)), (geometry_start, geometry_start, ET.tostring(arrays[0]))]
            write_with_edits(base, candidate_path, edits)
            with open_mapping(candidate_path) as candidate:
                verify_bytes(base, candidate, edits)
                reopened = field(candidate, 'manifest')[2]
                assert reopened == metadata
                positions, normals, uv, colors = columns(candidate, entry)
                error = float(np.max(abs((positions + entry['center'])*SCALE - mesh.triangles)))
                assert error < .00001 and np.isfinite(normals).all() and np.isfinite(uv).all()
                assert len(np.unique(colors.reshape(-1, 4), axis=0)) == 3
                modifications, pending, images, transfer = additions(
                    deepcopy(original), original, reopened, base, base, candidate, scope)
                assert not modifications and not images and len(pending) == len(transfer) == 1
        run(['/usr/bin/xmllint', '--nonet', '--stream', str(candidate_path)], check=True)
    except BaseException:
        if candidate_path.exists():
            candidate_path.unlink()
        raise

    patch_sha = digest(candidate_path)
    receipt = {
        'status': 'native_mesh_verified',
        'feature_id': FEATURE,
        'baseline': str(base_path),
        'base_sha256': digest(base_path),
        'candidate_path': str(candidate_path),
        'candidate_sha256': patch_sha,
        'native_node': NODE,
        'changed_nodes': [{'node': NODE, 'chunk': entry['chunk'], 'faces': entry['faces']}],
        'recipe_keys': {'new_mesh': entry['key'], 'placement_ids_changed': []},
        'merge_spec': {**scope, 'baseline': str(base_path), 'patch': str(candidate_path),
                       'patch_sha256': patch_sha},
        'sources': {
            'orthophoto': str((DETAIL.parents[1]/'.cache/worldblox/survey/raw/naip-2022/24e46ae809798600/rgba-nir.tif').resolve()),
            'as_built_photos': 'https://www.pudco.com/portfolio-items/maxwell-garage-uc-berkeley-berkeley-ca/',
            'fence_and_roof_interface': 'https://www.buildgc.com/wp-content/themes/buildgroup/resource/pdf/986/maxwell-parking-garage-family-field-website.pdf#page=1',
            'edge': f'{ARCHIVE}/edges.json#{EDGE}',
            'lidar_primary': str(ARCHIVE/'primary_lidar.npz'),
            'lidar_independent': str(ARCHIVE/'evaluation_only_lidar.npz'),
        },
        'observations': {
            'stations_m': [START, END], 'depth_at_ends_m': [intercept+slope*s for s in (START, END)],
            'top_source_elevation_m': TOP, 'deck_source_elevation_m': DECK,
            'survey_checks': survey_checks,
            'finish': 'Dark muted metal framing and open field screening using vertex colors.',
        },
        'physical_contact': {'roof_support': support, 'posts': len(stations),
                             'plate_penetration_m': .025, 'post_penetration_m': .06,
                             'walkable': False, 'collision_proxy': False},
        'verification': {
            'xml_stream_parse': True, 'geometry_max_readback_error_m': error,
            'unchanged_outside_manifest_payload_and_geometry_insert': True,
            'geographic_bounds_and_scale_unchanged': True,
            'collision_and_placement_bytes_unchanged': True,
            'merge_checked_native_additions': transfer,
            'embedded_source_photos': False, 'studio_run': False,
        },
        'limitations': ('Post spacing, screen weave and gauge, exact coatings, and base-plate geometry '
                        'are approximate. This models the surveyed northwest straight run.'),
    }
    (OUT/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({'node': NODE, 'faces': entry['faces'], 'contact': support,
                      'readback_error_m': error, 'sha256': patch_sha}))


if __name__ == '__main__':
    build()
