"""Add the photo-based north entrance canopy to the frozen v16 native place."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.parsers import expat

import numpy as np
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import (
    additions, field, folder_body, group_bytes, index_layout, layout, once,
    open_mapping, scoped_ids, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node

OUT = Path(__file__).resolve().parent
DETAIL = OUT.parents[1]
BASE = DETAIL / 'ground-photo-campus-v16-verified'
ARCHIVE = DETAIL.parent / 'wall-observability'
PHOTO = DETAIL / 'photo-reference/commons-937a4d00167492.jpg'
FEATURE = 'w31871980'
EDGE = FEATURE + '-e0001'
HOST = 'r00_c00_w31871980_0_0_0_building'
NODE = HOST + '-north-entrance-glass-canopy'
RECIPE = '149-warren-north-canopy'
LEFT, RIGHT = 7.4, 13.9
REAR, FRONT = -.10, 1.52
DATUM = 72.80
PITCH = -.075


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def decode(mapping, row):
    holder = ET.Element('Geometry')
    holder.append(ET.fromstring(group_bytes(mapping, 'Geometry', row['key'])))
    return geometry_columns(row, virtual_blobs(holder)[row['key']])


def observations():
    bands = {}
    for survey in ('primary_lidar', 'evaluation_only_lidar'):
        archive = ARCHIVE / (survey + '.npz')
        with np.load(archive, allow_pickle=False) as store:
            station, depth, elevation = store[EDGE][:, :3].T
        in_span = (station >= LEFT) & (station <= RIGHT)
        near_wall = in_span & (depth >= .18) & (depth <= .40)
        band = elevation[near_wall & (abs(elevation - DATUM) <= .10)]
        ground = elevation[in_span & (depth > .60) & (depth < 2.5) & (elevation < 68)]
        bands[survey] = {
            'path': str(archive), 'array_key': EDGE,
            'band_returns': len(band), 'band_median_m': float(np.median(band)) if len(band) else None,
            'nearby_ground_returns': len(ground),
            'nearby_ground_p90_m': float(np.percentile(ground, 90)),
        }
    assert bands['primary_lidar']['band_returns'] >= 60
    assert abs(bands['primary_lidar']['band_median_m'] - DATUM) < .04
    return bands


def canopy(start, along, outward, origin):
    pieces = []
    metal = (103, 111, 108, 255)
    flashing = (134, 143, 138, 255)
    glass = (129, 160, 156, 255)

    def beam(left, right, rear, front, bottom, top, color):
        piece = trimesh.creation.box()
        corners = piece.vertices.copy()
        s = np.where(corners[:, 0] < 0, left, right)
        d = np.where(corners[:, 2] < 0, rear, front)
        y = DATUM + PITCH * d + np.where(corners[:, 1] < 0, bottom, top)
        corners[:, [0, 2]] = start + s[:, None] * along + d[:, None] * outward
        corners[:, 1] = y
        piece.vertices = corners - origin
        if np.linalg.det(np.column_stack((along, outward))) < 0:
            piece.invert()
        # The native renderer converts linear vertex RGB to display sRGB.
        srgb = np.asarray(color[:3]) / 255
        linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
        piece.visual.vertex_colors = (*np.rint(linear * 255).astype(np.uint8), color[3])
        pieces.append(piece)

    beam(LEFT, RIGHT, REAR, .225, -.20, .014, flashing)
    beam(LEFT, RIGHT, FRONT - .09, FRONT, -.105, .012, metal)
    bars = np.linspace(LEFT + .036, RIGHT - .036, 6)
    for station in bars:
        beam(station - .036, station + .036, REAR, FRONT - .08, -.093, -.013, metal)
    for left, right in zip(bars, bars[1:]):
        beam(left + .031, right - .031, .22, FRONT - .085, -.019, -.005, glass)
    mesh = trimesh.util.concatenate(pieces)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    return mesh, bars


def wall_hits(mapping, wall, origin, scale, start, along, outward, bars):
    points = (decode(mapping, wall)[0] + wall['center']) * scale + origin
    depth = (points[:, :, [0, 2]] - start) @ outward
    plane = points[np.abs(depth).max(axis=1) < .025]
    assert len(plane)
    native_wall = trimesh.Trimesh(vertices=plane.reshape(-1, 3),
                                 faces=np.arange(plane.size // 3).reshape(-1, 3), process=False)
    stations = np.unique(np.r_[bars, np.linspace(LEFT + .03, RIGHT - .03, 25)])
    horizontal = start + stations[:, None] * along + .22 * outward
    starts = np.column_stack((horizontal[:, 0], np.full(len(stations), DATUM - .065), horizontal[:, 1]))
    direction = np.array([-outward[0], 0, -outward[1]])
    hits, ray_ids, _ = native_wall.ray.intersects_location(
        starts, np.tile(direction, (len(starts), 1)), multiple_hits=False)
    assert set(ray_ids) == set(range(len(stations)))
    error = float(np.abs((hits[:, [0, 2]] - start) @ outward).max())
    assert error < .025 and REAR < -error
    return {'ray_hits': len(ray_ids), 'ray_count': len(stations), 'wall_plane_max_error_m': error}


def verify_bytes_and_xml(base, candidate, edits):
    """Compare untouched ranges, hash both files, and parse candidate XML in one stream."""
    parser = expat.ParserCreate()
    hashes = hashlib.sha256(), hashlib.sha256()
    old_pos = new_pos = 0
    for old_start, old_end, replacement in [*sorted(edits), (len(base), len(base), b'')]:
        gap = old_start - old_pos
        for offset in range(0, gap, 4 << 20):
            width = min(4 << 20, gap - offset)
            original = base[old_pos + offset:old_pos + offset + width]
            saved = candidate[new_pos + offset:new_pos + offset + width]
            assert original == saved
            hashes[0].update(original)
            hashes[1].update(saved)
            parser.Parse(saved, False)
        saved = candidate[new_pos + gap:new_pos + gap + len(replacement)]
        assert saved == replacement
        hashes[0].update(base[old_start:old_end])
        hashes[1].update(saved)
        parser.Parse(saved, False)
        old_pos, new_pos = old_end, new_pos + gap + len(replacement)
    assert new_pos == len(candidate)
    parser.Parse(b'', True)
    return tuple(checksum.hexdigest() for checksum in hashes)


def build():
    base_path = once(BASE)
    candidate_path = OUT / base_path.name
    edge = read(ARCHIVE / 'edges.json')['features'][EDGE]
    start, along, outward = map(np.array, (edge['start'], edge['axis'], edge['outward']))
    origin = np.array(read(BASE / 'Rebuilt/geometry/manifest.json')['assembled_origin_east_up_south_m'])
    survey = observations()
    mesh, bars = canopy(start, along, outward, origin)
    spec = {'baseline': str(base_path), 'patch': str(candidate_path), 'nodes': '^' + NODE + '$', 'key': RECIPE}
    with open_mapping(base_path) as base:
        lo, hi, original = field(base, 'manifest')
        scale = original['metersPerStud']
        assert scale == .28
        rows = {row['node']: row for row in original['meshes'] if FEATURE in row['node']}
        contact = wall_hits(base, rows[HOST + '-wall-finish'], origin, scale, start, along, outward, bars)
        contact['collision_host'] = wall_hits(
            base, rows['Collision-' + HOST], origin, scale, start, along, outward, bars)
        contact['minimum_rear_overlap_m'] = -REAR - contact['wall_plane_max_error_m']
        contact['lowest_point_above_lidar_ground_p90_m'] = float(
            (mesh.bounds[0, 1] + origin[1]) - survey['primary_lidar']['nearby_ground_p90_m'])
        assert contact['lowest_point_above_lidar_ground_p90_m'] > 4.5

        metadata = deepcopy(original)
        geometry, images = ET.Element('Geometry'), ET.Element('Images')
        bounds = pack_node(np.eye(4), mesh, {'vertex_colors': mesh.visual.vertex_colors},
                           np.zeros(3), scale, geometry, images, metadata, NODE, None)
        assert len(bounds) == 1 and not len(images)
        assert np.all(bounds[0][0] >= original['bounds'][0])
        assert np.all(bounds[0][1] <= original['bounds'][1])
        row = metadata['meshes'][-1]
        row['walkable'] = False
        assert not row.get('collisionProxy') and not row['maps']
        assert row['key'] not in {before['key'] for before in original['meshes']}
        metadata['triangles'] += row['faces']
        position = folder_body(base, 'Geometry')
        edits = [(lo, hi, serialized(metadata)), (position, position, ET.tostring(geometry[0]))]
        write_with_edits(base, candidate_path, edits)
        try:
            with open_mapping(candidate_path) as candidate:
                base_sha, candidate_sha = verify_bytes_and_xml(base, candidate, edits)
                assert base_sha == read(BASE / 'Native payload verification.json')['sha256']
                actual = field(candidate, 'manifest')[2]
                assert actual == metadata
                assert not scoped_ids(index_layout(layout(base)), candidate, None)
                update, inserts, new_images, transferred = additions(
                    deepcopy(original), original, actual, base, base, candidate, spec)
                assert not update and not new_images and len(inserts) == len(transferred) == 1
                geometry_columns_saved = decode(candidate, row)
                xyz = geometry_columns_saved[0] * scale + np.asarray(row['center']) * scale
                vertex_error = float(np.abs(xyz - mesh.triangles).max())
                assert vertex_error < .00001
                assert np.array_equal(geometry_columns_saved[3], mesh.visual.vertex_colors[mesh.faces])
        except BaseException:
            candidate_path.unlink()
            raise

    spec['patch_sha256'] = candidate_sha
    receipt = {
        'status': 'native_mesh_verified', 'feature_id': FEATURE,
        'baseline': str(base_path), 'base_sha256': base_sha,
        'candidate_path': str(candidate_path), 'candidate_sha256': candidate_sha,
        'native_node': NODE, 'changed_nodes': [NODE],
        'recipe_keys': {'new_mesh': row['key'], 'added_placement_ids': [], 'removed_placement_ids': []},
        'merge_spec': spec, 'merge_transfer': transferred,
        'sources': {
            'architect_canopy_photos': 'https://www.hellermanus.com/uc-berkeley-earl-warren-hall',
            'north_entrance': 'https://odac.berkeley.edu/navigating-berkeley/buildings/offices',
            'archived_wall_context_photo': str(PHOTO),
            'archived_wall_context_photo_sha256': digest(PHOTO),
            'archived_wall_context_photo_url': 'https://commons.wikimedia.org/wiki/File:Earl_Warren_Hall_Mongolian_Oak.jpg',
            'mapped_edge': f'{ARCHIVE}/edges.json#{EDGE}',
            'lidar': survey,
        },
        'geometry': {
            'station_m': [LEFT, RIGHT], 'attachment_datum_m': DATUM, 'depth_m': [REAR, FRONT],
            'pitch_m_per_m': PITCH, 'glass_panels': len(bars) - 1,
            'material': 'Photo-derived opaque tinted glazing and gray-green metal via native vertex RGB',
        },
        'physical_contact': {'host_node': HOST + '-wall-finish', **contact},
        'verification': {
            'offline_xml_reopen': True, 'offline_native_payload_readback': True,
            'max_vertex_readback_error_m': vertex_error, 'rgba_readback_exact': True,
            'changed_mesh_chunks': 1, 'added_triangles': row['faces'], 'native_bounds_unchanged': True,
            'out_of_scope_bytes_identical': True, 'existing_route_and_collision_bytes_identical': True,
            'new_mesh_walkable': False, 'collision_proxy_added': False, 'source_images_embedded': False,
            'merge_checked_native_additions_accepted': True, 'studio_run': False,
        },
        'limitations': (
            'Primary airborne returns constrain the near-wall band and grade. The band is interpreted '
            'as the canopy attachment region. The holdout is sparse. Projection, slope, framing and '
            'glass tint are photo-based estimates. The native packer forces opaque vertex colors. '
            'Studio appearance was not observed.'
        ),
    }
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'contact': contact, 'verification': receipt['verification'], 'sha256': candidate_sha}, indent=2))


if __name__ == '__main__':
    build()
