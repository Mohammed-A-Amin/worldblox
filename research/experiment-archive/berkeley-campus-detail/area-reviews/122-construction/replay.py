"""Build the Alumni House recessed south canopy from frozen native controls."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import (
    additions, field, folder_body, group_bytes, once, open_mapping, serialized,
    write_with_edits,
)
from worldblox.studio import put_bytes
from worldblox.studio_preview import EXTENT_LIMIT, TRIANGLE_LIMIT, pack_corners

SITE = Path('build/berkeley-campus-detail').resolve()
BASE = SITE / 'ground-photo-campus-v14-verified'
OUT = Path(__file__).resolve().parent
FEATURE = 'w24025427'
EDGE = FEATURE + '-e0003'
PREFIX = 'r04_c03_' + FEATURE + '_'
OBSERVABILITY = Path('build/wall-observability').resolve()
PHOTOS = SITE / 'area-reviews/37'
SOURCES = json.loads((PHOTOS / 'review.json').read_text())
ORIGIN = np.array(json.loads((BASE / 'Rebuilt/geometry/manifest.json').read_text())[
    'assembled_origin_east_up_south_m'])
EDGE_DATA = json.loads((OBSERVABILITY / 'edges.json').read_text())['features'][EDGE]
START = np.array(EDGE_DATA['start'])
AXIS = np.array(EDGE_DATA['axis'])
OUTWARD = np.array(EDGE_DATA['outward'])
LENGTH = EDGE_DATA['length_m']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def decode(source, row):
    folder = ET.fromstring(b'<Geometry>' + group_bytes(source, 'Geometry', row['key']) + b'</Geometry>')
    return geometry_columns(row, virtual_blobs(folder)[row['key']])


def wall_local(points, scale):
    assembled = points * scale + ORIGIN
    offset = assembled[..., [0, 2]] - START
    return np.stack([offset @ AXIS, assembled[..., 1], offset @ OUTWARD], axis=-1)


def local_triangles(source, manifest, row):
    points = decode(source, row)[0] + row['center']
    return wall_local(points, manifest['metersPerStud'])


def surface_samples(surfaces, station, depth):
    ab = surfaces[:, 1] - surfaces[:, 0]
    ac = surfaces[:, 2] - surfaces[:, 0]
    ds = station - surfaces[:, 0, 0]
    dd = depth - surfaces[:, 0, 2]
    det = ab[:, 0] * ac[:, 2] - ab[:, 2] * ac[:, 0]
    valid = np.abs(det) > 1e-10
    denom = np.where(valid, det, 1)
    u = (ds * ac[:, 2] - dd * ac[:, 0]) / denom
    v = (ab[:, 0] * dd - ab[:, 2] * ds) / denom
    good = valid & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
    return (surfaces[:, 0, 1] + u * ab[:, 1] + v * ac[:, 1])[good]


def survey_probe(label):
    path = OBSERVABILITY / (label + '.npz')
    with np.load(path) as archive:
        station, depth, elevation, classification, _, _ = archive[EDGE].T
    plane = ((station > 2) & (station < 13) & (depth > -1.5) & (depth < 0.15)
             & (classification == 1) & (elevation > 79.65) & (elevation < 80.1))
    grade = ((station > 2) & (station < 13) & (depth > 0) & (depth < 2)
             & (classification == 2))
    return {'archive': str(path), 'roof_band_returns': int(plane.sum()),
            'roof_band_p10_p50_p90_m': np.percentile(elevation[plane], [10, 50, 90]).tolist(),
            'ground_returns': int(grade.sum()),
            'ground_p10_p50_p90_m': np.percentile(elevation[grade], [10, 50, 90]).tolist()}


def probe(source, manifest):
    host, = [row for row in manifest['meshes'] if row['node'] == PREFIX + '0_0_0_building-wall-finish']
    wall = local_triangles(source, manifest, host)
    wall = wall[(np.max(np.abs(wall[:, :, 2]), axis=1) < 0.004) &
                (wall[:, :, 0].min(axis=1) >= -0.004) & (wall[:, :, 0].max(axis=1) <= LENGTH + 0.004)]
    grounds = {}
    for row in manifest['meshes']:
        if not row['node'].startswith('r04_c03_') or not row['walkable']:
            continue
        # Only decode chunks whose centers can be within a Studio mesh extent.
        station, _, depth = wall_local(np.asarray(row['center']), manifest['metersPerStud'])
        radius = EXTENT_LIMIT * manifest['metersPerStud']
        if station < -radius or station > LENGTH + radius or abs(depth) > radius + 3:
            continue
        triangles = local_triangles(source, manifest, row)
        local = ((triangles[:, :, 0].max(axis=1) >= 0) &
                 (triangles[:, :, 0].min(axis=1) <= LENGTH) &
                 (triangles[:, :, 2].max(axis=1) >= 0) &
                 (triangles[:, :, 2].min(axis=1) <= 2))
        if local.any():
            grounds.setdefault(row['node'], []).append(triangles[local])
    grounds = {node: np.concatenate(chunks) for node, chunks in grounds.items()}
    return host, wall, grounds


def block(low, high):
    extent = np.subtract(high, low)
    center = np.add(low, high) / 2
    return trimesh.creation.box(extent, trimesh.transformations.translation_matrix(center))


def sign(center, baselines):
    from shapely import set_precision
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    # Single strokes for the photographed sans-serif capitals, viewed from the court.
    glyphs = {
        'A': ['00 24 40', '11 31'],
        'L': ['04 00 40'],
        'U': ['04 01 10 30 41 44'],
        'M': ['00 04 22 44 40'],
        'N': ['00 04 40 44'],
        'I': ['20 24'],
        'H': ['00 04', '02 42', '40 44'],
        'O': ['10 01 03 14 34 43 41 30 10'],
        'S': ['44 14 03 12 32 41 30 00'],
        'E': ['44 04 00 40', '02 32'],
    }
    words = 'ALUMNI HOUSE'
    widths = [0.127 if char != ' ' else 0.095 for char in words]
    start = center + sum(widths) / 2
    elevation, face_depth = baselines
    letters = []
    for char, width in zip(words, widths):
        if char != ' ':
            strokes = [
                LineString([(start - .022 - .019 * int(x), elevation + .026 * int(y))
                            for x, y in (tuple(point) for point in stroke.split())])
                for stroke in glyphs[char]
            ]
            glyph = unary_union(strokes).buffer(.0075, cap_style='flat', join_style='mitre')
            glyph = set_precision(glyph, .0001).simplify(.0001, preserve_topology=True)
            pieces = [glyph] if glyph.geom_type == 'Polygon' else glyph.geoms
            for piece in pieces:
                letter = trimesh.creation.extrude_polygon(piece, height=.021, engine='earcut')
                letter.apply_translation([0, 0, face_depth - .006])
                letters.append(letter)
        start -= width
    return trimesh.util.concatenate(letters)


def construct(wall, grounds):
    left, right = .08, 13.0
    back, front = -.16, .69
    soffit, top = 79.545, 79.88
    support_depth, radius = .55, .12
    wall_check = []
    for station in np.linspace(left + .10, right - .10, 17):
        depths = surface_samples(wall[:, :, [0, 2, 1]], station, soffit + .035)
        if depths.size:
            assert np.min(np.abs(depths)) < .004
            wall_check.append(float(station))
    assert len(wall_check) >= 15, wall_check

    fascia = block((left, soffit, back), (right, top, front))
    rails = [
        block((left, y, front - .009), (right, y + .026, front + depth))
        for y, depth in [(79.690, .022), (79.775, .032), (79.849, .024)]
    ]
    feet = []
    columns = []
    for station in (4.13, 8.98):
        rim = [(station, support_depth), *[
            (station + radius * np.cos(t), support_depth + radius * np.sin(t))
            for t in np.arange(16) * np.pi / 8
        ]]
        apron = grounds['r04_c03_concrete_2']
        grade = [float(surface_samples(apron, x, d).max()) for x, d in rim]
        for (x, d), y in zip(rim, grade):
            assert y >= surface_samples(grounds['r04_c03_ground'], x, d).max()
        bottom = min(grade) - .012
        assert max(grade) - bottom < .04 and soffit - max(grade) > 2.75
        feet.append({'station_m': station, 'outward_depth_m': support_depth,
                     'concrete_rim_navd88_m': [min(grade), max(grade)],
                     'column_bottom_navd88_m': bottom, 'soffit_overlap_m': .012})
        columns.append(trimesh.creation.cylinder(
            radius=radius, sections=24,
            segment=[(station, bottom, support_depth), (station, soffit + .012, support_depth)]))
    meshes = {
        'fascia': (fascia, [174, 147, 121, 255]),
        'horizontal-fascia-bands': (trimesh.util.concatenate(rails), [186, 159, 133, 255]),
        'round-columns': (trimesh.util.concatenate(columns), [173, 148, 121, 255]),
        'raised-name': (sign(6.555, (79.566, front)), [56, 54, 51, 255]),
    }
    observations = {
        'canopy_station_m': [left, right], 'canopy_depth_m': [back, front],
        'canopy_elevation_navd88_m': [soffit, top], 'column_diameter_m': 2 * radius,
        'sign_center_station_m': 6.555, 'sign_text': 'ALUMNI HOUSE',
        'host_contact_stations_m': wall_check, 'host_overlap_behind_edge_m': -back,
        'pavement_node': 'r04_c03_concrete_2', 'columns': feet,
    }
    return meshes, observations


def pack(meshes, scale):
    wrapper = ET.Element('Geometry')
    expected = []
    for name, (mesh, rgba) in meshes.items():
        assert mesh.is_watertight
        corners = mesh.triangles
        horizontal = (START + corners[..., 0, None] * AXIS + corners[..., 2, None] * OUTWARD)
        assembled = np.stack((horizontal[..., 0], corners[..., 1], horizontal[..., 1]), axis=-1)
        positions = (assembled - ORIGIN) / scale
        if np.linalg.det(np.column_stack((AXIS, OUTWARD))) < 0:
            positions = positions[:, ::-1]
            corners = corners[:, ::-1]
        points = positions.reshape(-1, 3)
        center = (points.min(0) + points.max(0)) / 2
        normals = trimesh.unitize(np.cross(positions[:, 1] - positions[:, 0],
                                          positions[:, 2] - positions[:, 0]))
        assert np.allclose(np.linalg.norm(normals, axis=-1), 1)
        assert len(corners) <= TRIANGLE_LIMIT and np.ptp(points, axis=0).max() <= EXTENT_LIMIT
        attrs = (positions - center, np.repeat(normals[:, None, :], 3, axis=1),
                 corners[..., :2], np.broadcast_to(rgba, (*positions.shape[:2], 4)))
        blob, counts = pack_corners(list(zip(attrs, ('<f4', '<f4', '<f4', 'u1'), strict=True)))
        key = 'alumni-south-' + name
        put_bytes(wrapper, key, blob)
        row = dict(node=PREFIX + key, tile=None, key=key, chunk=1, center=center.tolist(),
                   counts=counts, faces=len(corners), maps={}, doubleSided=False, walkable=False)
        expected.append((row, positions, rgba))
    return b''.join(ET.tostring(item) for item in wrapper), expected


def verify(source, candidate, edits, before, after, expected):
    cursor = candidate_cursor = 0
    for start, end, data in [*sorted(edits), (len(source), len(source), b'')]:
        for offset in range(0, start - cursor, 4 << 20):
            size = min(4 << 20, start - cursor - offset)
            assert source[cursor + offset:cursor + offset + size] == candidate[
                candidate_cursor + offset:candidate_cursor + offset + size]
        candidate_cursor += start - cursor
        assert candidate[candidate_cursor:candidate_cursor + len(data)] == data
        candidate_cursor += len(data)
        cursor = end
    assert candidate_cursor == len(candidate)
    actual = field(candidate, 'manifest')[2]
    assert actual == after
    errors = []
    for row, positions, rgba in expected:
        relative, n, uv, color = decode(candidate, row)
        assert np.isfinite(relative).all() and np.isfinite(uv).all()
        assert np.allclose(np.linalg.norm(n, axis=-1), 1) and np.all(color == rgba)
        error = np.max(np.abs(relative + row['center'] - positions)) * actual['metersPerStud']
        assert error < 1e-5 and not row['walkable']
        errors.append(float(error))
    spec = {'key': '122', 'nodes': '^' + PREFIX + 'alumni-south-'}
    changes, groups, images, transfer = additions(
        {**before, 'meshes': before['meshes'].copy(), 'images': before['images'].copy()},
        before, actual, source, source, candidate, spec)
    assert not changes and not images and len(groups) == len(transfer) == len(expected)
    return {'unchanged_xml_spans_byte_identical': True, 'placement_changes': 0,
            'readback_max_vertex_error_m': max(errors), 'merge_transfer_probe': transfer}


def main():
    base_path = once(BASE)
    candidate_path = OUT / 'Alumni House South Candidate.rbxlx'
    sources = [entry for entry in SOURCES['sources'] if entry['file'].startswith('alumni-')]
    for photo in sources:
        photo['local_path'] = str(PHOTOS / photo['file'])
        assert digest(Path(photo['local_path'])) == photo['sha256']
    flights = {label: survey_probe(label) for label in ('primary_lidar', 'evaluation_only_lidar')}
    with open_mapping(base_path) as source:
        start, end, before = field(source, 'manifest')
        host, wall, grounds = probe(source, before)
        meshes, observations = construct(wall, grounds)
        payload, expected = pack(meshes, before['metersPerStud'])
        rows = [row for row, _, _ in expected]
        assert not ({row['key'] for row in rows} & {row['key'] for row in before['meshes']})
        after = {**before, 'meshes': before['meshes'] + rows,
                 'triangles': before['triangles'] + sum(row['faces'] for row in rows)}
        insert = folder_body(source, 'Geometry')
        edits = [(start, end, serialized(after)), (insert, insert, payload)]
        write_with_edits(source, candidate_path, edits)
        with open_mapping(candidate_path) as candidate:
            verification = verify(source, candidate, edits, before, after, expected)
    base_sha, candidate_sha = digest(base_path), digest(candidate_path)
    receipt = {
        'status': 'verified_offline_native_readback', 'feature_id': FEATURE, 'edge_id': EDGE,
        'baseline': str(base_path), 'base_sha256': base_sha,
        'patch': str(candidate_path), 'candidate_path': str(candidate_path),
        'patch_sha256': candidate_sha, 'candidate_sha256': candidate_sha,
        'nodes': '^' + PREFIX + 'alumni-south-', 'placements': None, 'key': '122',
        'affected_node_names': [row['node'] for row in rows],
        'recipe_keys': [row['key'] for row in rows],
        'host_node': host['node'], 'host_recipe_key': host['key'],
        'sources': {'photos': sources, 'edge_inventory': str(OBSERVABILITY / 'edges.json'),
                    'area_review': str(PHOTOS / 'review.json'), 'lidar': flights},
        'observations_and_contacts': observations,
        'verification': verification,
        'limitations': [
            'Prior area review preferred e0001. This replay selects e0003 from the lower, continuous '
            'roof returns in both flights, the east wing projecting south on the right of the photo, '
            'and the native approach pavement underneath the photographed center bay.',
            'LiDAR constrains roof elevation and approach grade. Fascia depth, span endpoints, band '
            'profile, column spacing and lettering are photo-informed estimates. Exact ground '
            'stationing and canopy depth lack an independent photo-to-survey fit.',
            'The recessed glazing and adjoining bays were held. This adds exterior relief only. '
            'Existing collision stays byte-identical. Studio was not run.',
        ],
    }
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({key: receipt[key] for key in ('status', 'patch', 'patch_sha256', 'verification')}, indent=2))


if __name__ == '__main__':
    main()
