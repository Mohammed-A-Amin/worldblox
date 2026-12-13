"""Rebuild the Bakar Bancroft concrete plane in the verified v14 native place."""
import copy
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import (
    additions, apply_layout, field, folder_body, group_bytes, index_layout, layout,
    open_mapping, once, scoped_ids, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node

OUT = Path(__file__).resolve().parent
DETAIL = OUT.parents[1]
BASE = DETAIL / 'ground-photo-campus-v14-verified'
ARCHIVE = DETAIL.parent / 'wall-observability'
FEATURE = 'w24025033'
EDGE = FEATURE + '-e0025'
WALL = FEATURE + '-0-25'
HOST = 'r05_c06_w24025033_0_0_0_building'
NODE = HOST + '-bancroft-board-formed-wall'
SCALE = .28
CAP = 97.15
START, END = .28, 25.04
BACK = -.075


def digest(path):
    with path.open('rb') as stream:
        from hashlib import file_digest
        return file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def blob(mapping, key):
    holder = ET.Element('Geometry')
    holder.append(ET.fromstring(group_bytes(mapping, 'Geometry', key)))
    return virtual_blobs(holder)[key]


def xyz(row, mapping, origin):
    return (geometry_columns(row, blob(mapping, row['key']))[0] + row['center']) * SCALE + origin


def observation(key):
    with np.load(ARCHIVE / f'{key}.npz', allow_pickle=False) as store:
        points = store[EDGE]
    wall = points[(points[:, 2] >= 93.3) & (points[:, 2] < 97.05)
                  & (abs(points[:, 1]) < .65)]
    cap = points[(points[:, 2] >= 96.9) & (points[:, 2] < 97.6) & (points[:, 1] < 0)]
    return {'wall_return_count': len(wall), 'wall_depth_p10_p50_p90_m':
            np.percentile(wall[:, 1], [10, 50, 90]).tolist(),
            'cap_return_count': len(cap), 'cap_height_median_m': float(np.median(cap[:, 2]))}


def front(station):
    return .29 - .002 * station


def toe(station):
    # Follow the rise visible in the archived ground returns and tuck behind grade.
    return 90.64 + .065 * station


def mesh_for(edge, origin):
    along, outward, start = map(np.asarray, (edge['axis'], edge['outward'], edge['start']))
    pieces = []

    def solid(a, b, lower, upper, rear, outer, color):
        part = trimesh.creation.box()
        vertices = part.vertices.copy()
        station = np.where(vertices[:, 0] < 0, a, b)
        depth = np.where(vertices[:, 2] < 0, rear(station), outer(station))
        vertices[:, 1] = np.where(vertices[:, 1] < 0, lower(station), upper(station))
        vertices[:, [0, 2]] = start + station[:, None] * along + depth[:, None] * outward
        part.vertices = vertices - origin
        if np.linalg.det(np.column_stack((along, outward))) < 0:
            part.invert()
        part.visual.vertex_colors = (*color, 255)
        pieces.append(part)

    solid(START, END, toe, lambda s: CAP, lambda s: BACK, lambda s: front(s) - .024, (128, 127, 120))
    # Horizontal pours and staggered sheet ends are visible in the survey photos.
    # Model shallow reveals in the relief, with a continuous backing beneath them.
    levels = [91., 92.12, 93.13, 94.15, 95.17, 96.19, CAP]
    palette = [(156, 153, 144), (164, 160, 151), (161, 158, 149), (168, 165, 155)]
    for course, (low, high) in enumerate(zip(levels, levels[1:])):
        joints = np.arange(START + 1.35 + .71 * (course % 3), END - .7, 2.85)
        stations = [START, *joints, END]
        for panel, (a, b) in enumerate(zip(stations, stations[1:])):
            if toe(a) >= high - .008:
                continue
            # Clip a running bottom course to the sloped toe.
            a = max(a, (low - 90.64) / .065 if course == 0 else a)
            b = min(b, (high - .009 - 90.64) / .065)
            if b - a <= .04:
                continue
            solid(a + .008, b - .008, lambda s: np.maximum(toe(s), low + .006),
                  lambda s: high if high == CAP else high - .008,
                  lambda s: front(s) - .032, front,
                  palette[(2 * course + panel) % len(palette)])
    combined = trimesh.util.concatenate(pieces)
    if not combined.is_watertight or not combined.is_winding_consistent or combined.volume <= 0:
        raise ValueError('Concrete pieces must be closed, outward-facing solids')
    return combined


def verify_unchanged(base, candidate, edits):
    old_position = new_position = 0
    for a, b, replacement in sorted(edits):
        size = a - old_position
        for off in range(0, size, 4 << 20):
            width = min(4 << 20, size - off)
            assert base[old_position+off:old_position+off+width] == candidate[new_position+off:new_position+off+width]
        assert candidate[new_position+size:new_position+size+len(replacement)] == replacement
        old_position, new_position = b, new_position + size + len(replacement)
    assert len(base) - old_position == len(candidate) - new_position
    for off in range(0, len(base) - old_position, 4 << 20):
        assert base[old_position+off:old_position+off+(4<<20)] == candidate[new_position+off:new_position+off+(4<<20)]


def build():
    base_path = once(BASE)
    path = OUT / base_path.name
    geometry = read(BASE / 'Rebuilt/geometry/manifest.json')
    origin = np.array(geometry['assembled_origin_east_up_south_m'])
    evidence = geometry['wall_observations']
    assert digest(ARCHIVE / 'edges.json') == evidence['edge_index_sha256']
    assert digest(ARCHIVE / 'primary_lidar.npz') == evidence['primary_sha256']
    edge = read(ARCHIVE / 'edges.json')['features'][EDGE]
    primary = observation('primary_lidar')
    independent = observation('evaluation_only_lidar')
    assert abs(primary['cap_height_median_m'] - CAP) < .08
    assert abs(independent['cap_height_median_m'] - CAP) < .20
    assert abs(primary['wall_depth_p10_p50_p90_m'][1] - front(12)) < .025

    mesh = mesh_for(edge, origin)
    with open_mapping(base_path) as base:
        a, b, original = field(base, 'manifest')
        assert original['metersPerStud'] == SCALE
        assert read(base_path.with_name('conversion.json')) == {'place': base_path.name, **original}
        rows = {r['node']: r for r in original['meshes'] if FEATURE in r['node']}
        collision = rows['Collision-' + HOST]
        host = rows[HOST + '-wall-finish']
        start, along, outward = map(np.asarray, (edge['start'], edge['axis'], edge['outward']))
        host_xyz = xyz(collision, base, origin)
        horizontal = host_xyz[:, :, [0, 2]] - start
        mask = (np.max(abs(horizontal @ outward), axis=1) < .01)
        support = host_xyz[mask]
        assert len(support) == 2
        assert np.min(horizontal[mask] @ along) < START
        assert np.max(horizontal[mask] @ along) > END
        assert support[:,:,1].min() < toe(START) < CAP < support[:,:,1].max()
        # The native visual plane also provides direct attachment over the rebuilt span.
        visible = xyz(host, base, origin)
        relative = visible[:, :, [0, 2]] - start
        on_plane = np.max(abs(relative @ outward), axis=1) < .01
        plane = trimesh.Trimesh(vertices=visible[on_plane].reshape(-1, 3),
                               faces=np.arange(3*on_plane.sum()).reshape(-1, 3), process=False)
        stations = np.linspace(START+.05, END-.05, 13)
        points = start + stations[:, None]*along + .50*outward
        ray_points = np.concatenate([np.column_stack((points[:,0], np.full(len(points), height), points[:,1]))
                                     for height in (92.6, 94., 96., CAP-.02)])
        locations, hit_ids, _ = plane.ray.intersects_location(
            ray_points, np.tile([-outward[0], 0, -outward[1]], (len(ray_points), 1)),
            multiple_hits=False)
        print("Wall ray hits", len(hit_ids), "missing", np.setdiff1d(np.arange(len(ray_points)), hit_ids), flush=True)
        assert len(hit_ids) >= 40 and set(hit_ids % len(stations)) == set(range(len(stations)))
        deviations = abs((locations[:, [0,2]]-start) @ outward)
        assert deviations.max() < .01

        meta = copy.deepcopy(original)
        arrays = ET.Element('Geometry')
        extents = pack_node(np.eye(4), mesh, {'vertex_colors': mesh.visual.vertex_colors},
                            np.zeros(3), SCALE, arrays, ET.Element('Images'), meta, NODE, None)
        assert len(extents) == 1
        assert np.all(extents[0][0] >= meta['bounds'][0]) and np.all(extents[0][1] <= meta['bounds'][1])
        entry = meta['meshes'][-1]
        assert entry['key'] not in {row['key'] for row in original['meshes']}
        entry['walkable'] = False
        assert not entry.get('collisionProxy') and not entry['maps']
        meta['triangles'] += len(mesh.faces)
        index = index_layout(layout(base))
        changes = {key: (item, None) for key, item in index.items()
                   if item[1].get('feature') == FEATURE and item[1].get('wall') == WALL
                   and (key.startswith(f'trim-{WALL}-base-0-')
                        or (key.startswith(f'facade-{WALL}-') and key.endswith('-2')))}
        assert len(changes) == 16
        pos = folder_body(base, 'Geometry')
        edits = [(a, b, serialized(meta)), (pos, pos, ET.tostring(arrays[0]))]
        edits.extend(apply_layout(base, changes))
        write_with_edits(base, path, edits)
        try:
            with open_mapping(path) as candidate:
                assert field(candidate, 'manifest')[2] == meta
                verify_unchanged(base, candidate, edits)
                actual_changes = scoped_ids(index, candidate, rf'^(facade|trim)-{WALL}-')
                assert actual_changes == changes
                verify_spec = {'nodes': '^' + NODE + '$', 'key': '129-bakar'}
                _, transfers, images, audit = additions(copy.deepcopy(original), original, meta,
                                                        base, base, candidate, verify_spec)
                assert len(transfers) == len(audit) == 1 and not images
                packed = xyz(entry, candidate, origin)
                error = float(np.max(abs(packed - (mesh.triangles + origin))))
                assert error < .00001
        except BaseException:
            path.unlink()
            raise

        receipt = {
            'status': 'native_mesh_verified', 'feature_id': FEATURE,
            'baseline': str(base_path), 'base_sha256': digest(base_path),
            'candidate_path': str(path), 'candidate_sha256': digest(path),
            'native_node': NODE, 'recipe_keys': {'new_mesh': entry['key'], 'removed_modules': sorted(changes)},
            'merge_spec': {'baseline': str(base_path), 'patch': str(path),
                           'nodes': verify_spec['nodes'], 'key': verify_spec['key'],
                           'placements': rf'^(facade|trim)-{WALL}-'},
            'host_nodes': {'visual': host['node'], 'collision': collision['node']},
            'host_collision_sha256': sha256(blob(base, collision['key'])).hexdigest(),
            'sources': {
                '2023_photo_survey': 'https://capitalstrategies.berkeley.edu/sites/default/files/appendixd_hrtr.pdf#page=51',
                'historic_photo': 'https://commons.wikimedia.org/wiki/File:Berkeley_Art_Museum_and_Pacific_Film_Archive.jpeg',
                'edge': f'{ARCHIVE}/edges.json#{EDGE}',
                'lidar_primary': str(ARCHIVE / 'primary_lidar.npz'),
                'lidar_independent': str(ARCHIVE / 'evaluation_only_lidar.npz'),
            },
            'observations': {'photos': 'Blank board-formed concrete with long horizontal pour lines and staggered vertical formwork joints. The rebuild represents the low north wall plane.',
                             'primary_lidar': primary, 'independent_lidar': independent,
                             'wall_station_m': [START, END], 'cap_source_elevation_m': CAP,
                             'face_outward_depth_at_ends_m': front(np.array([START, END])).tolist(),
                             'base_source_elevation_m': [toe(START), toe(END)]},
            'physical_contact': {'host_penetration_m': -BACK,
                                 'visual_wall_ray_hits': len(locations),
                                 'wall_plane_max_error_m': float(deviations.max()),
                                 'walkable': False, 'collision_proxy': False},
            'verification': {'faces': len(mesh.faces), 'max_vertex_readback_error_m': error,
                             'unchanged_outside_manifest_geometry_insert_and_scoped_placement_edits': True,
                             'merge_checked_native_additions_accepted': True, 'studio_run': False},
            'limitations': 'Seam layout, concrete shades, toe and the last ~2 m at either end are inferred. The independent flight corroborates cap height and has sparse, offset wall returns. The upper shell, existing surveyed band, entry canopy and signs were held.',
        }
        receipt['merge_spec']['patch_sha256'] = receipt['candidate_sha256']
        (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps({'faces': len(mesh.faces), 'max_error_m': error,
                          'wall_hits': len(locations), 'scoped_module_removals': len(changes),
                          'candidate_sha256': receipt['candidate_sha256']}, indent=2))


if __name__ == '__main__':
    build()
