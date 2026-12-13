"""Splice a photo- and LiDAR-grounded Hildebrand facade into the v16 place."""

import copy
from hashlib import file_digest
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import (
    additions, apply_layout, field, folder_body, group_bytes, index_layout, layout,
    open_mapping, once, read, scoped_ids, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node

OUT = Path(__file__).resolve().parent
DETAIL = OUT.parents[1]
BASE = DETAIL / 'ground-photo-campus-v16-verified'
ARCHIVE = DETAIL.parent / 'wall-observability'
PHOTO = DETAIL / 'photo-reference/caf952ece29aa5e6.jpg'
RETROFIT = DETAIL.parent / 'chemistry-material-evidence/hildebrand.jpg'
FEATURE = 'w24025035'
EDGE = FEATURE + '-e0004'
WALL = FEATURE + '-0-3'
HOST = 'r02_c06_w24025035_0_0_0_building'
NODE = HOST + '-north-ribbon-glazing'
PLACEMENTS = rf'^facade-{WALL}-[0-9]+-[23]$'
SCALE = .28
LEDGE_TOPS = (112.19, 115.86, 119.53)
START = .78
END = 33.02
BACK = -.19


def checksum(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def columns(mapping, row):
    holder = ET.Element('Geometry')
    holder.append(ET.fromstring(group_bytes(mapping, 'Geometry', row['key'])))
    return geometry_columns(row, virtual_blobs(holder)[row['key']])


def metric_positions(mapping, row, origin):
    return (columns(mapping, row)[0] + row['center']) * SCALE + origin


def lidar_observations(path):
    with np.load(path, allow_pickle=False) as data:
        points = data[EDGE]
    results = []
    for top in LEDGE_TOPS:
        hits = points[(points[:, 0] > 1.) & (points[:, 0] < 32.)
                      & (abs(points[:, 1]) < .30) & (abs(points[:, 2] - top) < .40)]
        covered_bins = len(np.unique(np.floor(hits[:, 0] / 4)))
        median = float(np.median(hits[:, 2]))
        assert len(hits) >= 20 and covered_bins == 8 and abs(median - top) < .15
        results.append({'modeled_top_m': top, 'hits': len(hits),
                        'four_meter_station_bins': covered_bins,
                        'observed_median_m': median,
                        'observed_depth_p05_p50_p95_m':
                            np.percentile(hits[:, 1], [5, 50, 95]).tolist()})
    return results


def facade(edge, origin):
    axis, outward, start = map(np.asarray, (edge['axis'], edge['outward'], edge['start']))
    pieces = []

    def box(a, b, bottom, top, back, front, color):
        part = trimesh.creation.box()
        coords = part.vertices.copy()
        station = np.where(coords[:, 0] < 0, a, b)
        depth = np.where(coords[:, 2] < 0, back, front)
        coords[:, 1] = np.where(coords[:, 1] < 0, bottom, top)
        coords[:, [0, 2]] = start + station[:, None] * axis + depth[:, None] * outward
        part.vertices = coords - origin
        if np.linalg.det(np.column_stack((axis, outward))) < 0:
            part.invert()
        part.visual.vertex_colors = (*color, 255)
        pieces.append(part)

    for top, thickness in zip(LEDGE_TOPS, (.65, .35, .32)):
        box(START, END, top - thickness, top, BACK, .15, (191, 185, 171))
    for level, (low, high) in enumerate(zip(LEDGE_TOPS, LEDGE_TOPS[1:])):
        high -= (.35, .32)[level]
        transom = low + .88
        # The backing penetrates the host wall and supports the glazing and shallow frames.
        box(START, END, low - .012, high + .012, BACK, .035, (50, 48, 44))
        stations = np.linspace(START + .055, END - .055, 32)
        glazing = [(92, 98, 98), (102, 106, 102), (81, 89, 89), (111, 111, 104)]
        for index, (a, b) in enumerate(zip(stations, stations[1:])):
            box(a + .020, b - .020, transom, high, .027, .043,
                glazing[(index + 2 * level) % len(glazing)])
            box(a + .020, b - .020, low, transom, .027, .043,
                (66 + 3 * (index % 3), 68, 65))
        for station in stations:
            box(station - .023, station + .023, low, high, .027, .072, (54, 50, 45))
        box(START, END, transom - .023, transom + .023, .028, .074, (61, 55, 48))
    mesh = trimesh.util.concatenate(pieces)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert all(part.volume > 0 for part in pieces)
    return mesh


def verify_attachment(mapping, visual, collision, origin, edge):
    axis, outward, start = map(np.asarray, (edge['axis'], edge['outward'], edge['start']))
    stations = np.linspace(START + .03, END - .03, 65)
    heights = np.linspace(LEDGE_TOPS[0] - .64, LEDGE_TOPS[-1] - .01, 33)
    horizontal = start + stations[:, None] * axis + .4 * outward
    starts = np.concatenate([np.column_stack((horizontal[:, 0], np.full(len(stations), height),
                                              horizontal[:, 1])) for height in heights])
    directions = np.tile([-outward[0], 0, -outward[1]], (len(starts), 1))

    def plane_hits(row):
        triangles = metric_positions(mapping, row, origin)
        depth = (triangles[:, :, [0, 2]] - start) @ outward
        wall = triangles[np.max(abs(depth), axis=1) < .018]
        surface = trimesh.Trimesh(vertices=wall.reshape(-1, 3),
                                  faces=np.arange(3 * len(wall)).reshape(-1, 3), process=False)
        hits, indices, _ = surface.ray.intersects_location(starts, directions, multiple_hits=False)
        depths = (hits[:, [0, 2]] - start) @ outward
        return indices, depths

    visual_hits, visual_depths = plane_hits(visual)
    collision_hits, collision_depths = plane_hits(collision)
    supported = np.isin(np.arange(len(starts)), visual_hits).reshape(len(heights), len(stations))
    # Existing visual openings are spanned by ribbons attached to the surrounding wall.
    for bottom, top in ((111.54, 112.19), (112.19, 115.51), (115.51, 115.86),
                        (115.86, 119.21), (119.21, 119.53)):
        inside = (heights > bottom) & (heights < top)
        assert np.any(supported[inside].all(axis=1))
    assert len(collision_hits) == len(starts)
    assert max(abs(collision_depths)) < .018 and max(abs(visual_depths)) < .018
    return {'visual_host': visual['node'], 'collision_host': collision['node'],
            'visual_host_rays_hit': len(visual_hits), 'collision_host_rays_hit': len(collision_hits),
            'rays_per_host': len(starts), 'all_five_components_cross_full_width_visual_support': True,
            'maximum_wall_plane_error_m': float(max(abs(collision_depths))),
            'minimum_backing_penetration_m': float(min(collision_depths) - BACK),
            'walkable': False, 'collision_proxy': False}


def assert_identical_surroundings(base, output, edits):
    old_cursor = new_cursor = 0
    for start, stop, replacement in sorted([*edits, (len(base), len(base), b'')]):
        width = start - old_cursor
        for offset in range(0, width, 4 << 20):
            step = min(4 << 20, width - offset)
            assert base[old_cursor + offset:old_cursor + offset + step] == (
                output[new_cursor + offset:new_cursor + offset + step])
        new_cursor += width
        assert output[new_cursor:new_cursor + len(replacement)] == replacement
        new_cursor += len(replacement)
        old_cursor = stop
    assert new_cursor == len(output)


def build():
    base_path = once(BASE)
    output = OUT / 'Hildebrand Hall North Ribbon Candidate.rbxlx'
    if output.exists():
        raise FileExistsError(output)
    edge_path = ARCHIVE / 'edges.json'
    edge = read(edge_path)['features'][EDGE]
    evidence = BASE / 'Rebuilt/geometry/manifest.json'
    source = read(evidence)
    origin = np.array(source['assembled_origin_east_up_south_m'])
    assert edge['feature'] == FEATURE and END < edge['length_m']
    primary = ARCHIVE / 'primary_lidar.npz'
    independent = ARCHIVE / 'evaluation_only_lidar.npz'
    observed = {str(path): lidar_observations(path) for path in (primary, independent)}
    mesh = facade(edge, origin)
    spec = {'key': '139-hildebrand', 'baseline': str(base_path), 'patch': str(output),
            'nodes': '^' + re.escape(NODE) + '$', 'placements': PLACEMENTS}
    with open_mapping(base_path) as base:
        lo, hi, original = field(base, 'manifest')
        assert read(base_path.with_name('conversion.json')) == {'place': base_path.name, **original}
        assert original['metersPerStud'] == SCALE
        rows = {row['node']: row for row in original['meshes'] if FEATURE in row['node']}
        attachment = verify_attachment(base, rows[HOST + '-wall-finish'],
                                       rows['Collision-' + HOST], origin, edge)
        meta = copy.deepcopy(original)
        arrays = ET.Element('Geometry')
        extents = pack_node(np.eye(4), mesh, {'vertex_colors': mesh.visual.vertex_colors},
                            np.zeros(3), SCALE, arrays, ET.Element('Images'), meta, NODE, None)
        assert len(extents) == 1
        assert np.all(extents[0][0] >= meta['bounds'][0]) and np.all(extents[0][1] <= meta['bounds'][1])
        entry = meta['meshes'][-1]
        entry['walkable'] = False
        assert not entry['maps'] and not entry.get('collisionProxy')
        assert entry['key'] not in {row['key'] for row in original['meshes']}
        meta['triangles'] += entry['faces']
        index = index_layout(layout(base))
        changes = {key: (value, None) for key, value in index.items() if re.fullmatch(PLACEMENTS, key)}
        assert len(changes) == 22
        assert all(row['feature'] == FEATURE and row['wall'] == WALL
                   for (_, row), _ in changes.values())
        recipe_edits = apply_layout(base, changes)
        geometry_insert = folder_body(base, 'Geometry')
        edits = [(lo, hi, serialized(meta)), (geometry_insert, geometry_insert, ET.tostring(arrays[0])),
                 *recipe_edits]
        try:
            write_with_edits(base, output, edits)
            with open_mapping(output) as candidate:
                assert_identical_surroundings(base, candidate, edits)
                assert field(candidate, 'manifest')[2] == meta
                assert scoped_ids(index, candidate, PLACEMENTS) == changes
                _, packs, images, transfers = additions(copy.deepcopy(original), original, meta,
                                                         base, base, candidate, spec)
                assert len(packs) == len(transfers) == 1 and not images
                position, normals, uv, colors = columns(candidate, entry)
                decoded = (position + entry['center']) * SCALE
                error = float(np.max(abs(decoded - mesh.triangles)))
                assert error < .00001
                assert np.allclose(np.linalg.norm(normals, axis=2), 1, atol=1e-6)
                assert np.array_equal(colors, mesh.visual.vertex_colors[mesh.faces])
                assert np.all(uv == 0)
            document = ET.parse(output)
            assert document.getroot().tag == 'roblox'
        except BaseException:
            output.unlink(missing_ok=True)
            raise

    spec['patch_sha256'] = checksum(output)
    receipt = {
        'status': 'native_mesh_verified',
        'feature_id': FEATURE, 'baseline': str(base_path), 'base_sha256': checksum(base_path),
        'candidate_path': str(output), 'candidate_sha256': spec['patch_sha256'],
        'changed_nodes': [entry], 'native_node': NODE, 'merge_spec': spec,
        'recipe_keys': {'new_mesh': entry['key'], 'removed_modules': sorted(changes)},
        'sources': {
            'official_campus_photo': {'path': str(PHOTO), 'sha256': checksum(PHOTO),
                'url': 'https://www.berkeley.edu/wp-content/uploads/2024/04/hildebrand.jpg'},
            'archived_retrofit_photo': {'path': str(RETROFIT), 'sha256': checksum(RETROFIT)},
            'mapped_edge': {'path': str(edge_path), 'id': EDGE, 'sha256': checksum(edge_path)},
            'lidar': {str(path): checksum(path) for path in (primary, independent)},
        },
        'observations': {
            'orientation': 'Matched the north short face and the west long return in the archive photo using the Old Chemistry Building cupola west of Hildebrand.',
            'design': 'Two horizontally continuous dark-glazed ribbons with narrow mullions and lighter continuous concrete spandrels.',
            'station_span_m': [START, END], 'primary_and_heldout_lidar': observed,
        },
        'physical_contact': attachment,
        'verification': {'full_native_xml_reopen': True, 'maximum_vertex_readback_error_m': error,
                         'outside_splice_bytes_identical': True, 'original_bounds_and_scale_preserved': True,
                         'existing_collision_and_runtime_bytes_identical': True,
                         'merge_checked_native_scoped_ids_and_additions_accepted': True,
                         'merge_transfer': transfers, 'embedded_image_count_added': 0, 'studio_run': False},
        'limitations': 'Ledge elevations are survey-constrained. Glazing setback, frame pitch, concrete thickness and material colors are photo-based estimates. The lower braced level and interior were outside this reconstruction.',
    }
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'output_sha256': spec['patch_sha256'], 'attachment': attachment,
                      'transfer': transfers, 'readback_error_m': error}, indent=2))


if __name__ == '__main__':
    build()
