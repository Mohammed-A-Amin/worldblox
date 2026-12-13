"""Patch one north-facing Social Sciences Building window in the v16 native place."""
import copy
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns, virtual_blobs
from merge_checked_native import (
    additions, apply_layout, field, folder_body, group_bytes, index_layout, layout,
    once, open_mapping, scoped_ids, serialized, write_with_edits,
)
from worldblox.studio_preview import pack_node

OUT = Path(__file__).resolve().parent
DETAIL = OUT.parents[1]
BASE = DETAIL / 'ground-photo-campus-v16-verified'
ROOT = DETAIL.parents[1]
FEATURE = 'r11307386'
HOST = 'r04_c05_r11307386_0_0_0_building'
NODE = HOST + '-north-courtyard-window'
PLACEMENT = 'facade-r11307386-0-5-1-0'
PHOTO = DETAIL / 'accessibility-photos/327e5e2171e01c74a9.jpg'
SCALE = .28


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def columns(mapping, row):
    root = ET.Element('Geometry')
    root.append(ET.fromstring(group_bytes(mapping, 'Geometry', row['key'])))
    return geometry_columns(row, virtual_blobs(root)[row['key']])


def triangles(mapping, row, origin):
    return (columns(mapping, row)[0] + row['center']) * SCALE + origin


def as_mesh(triangles):
    points = triangles.reshape(-1, 3)
    return trimesh.Trimesh(vertices=points, faces=np.arange(len(points)).reshape(-1, 3),
                           process=False)


def window_mesh(start, along, outward, origin):
    parts = []

    def box(left, right, bottom, top, back, front, rgb):
        shape = trimesh.creation.box(extents=(right-left, top-bottom, front-back))
        points = shape.vertices + [(left+right)/2, (bottom+top)/2, (back+front)/2]
        shape.vertices = np.column_stack((
            start[0] + points[:, 0]*along[0] + points[:, 2]*outward[0],
            points[:, 1],
            start[1] + points[:, 0]*along[1] + points[:, 2]*outward[1],
        )) - origin
        shape.invert()
        shape.visual.vertex_colors = (*rgb, 255)
        parts.append(shape)

    # Bridge the previous aperture at both jambs, then line the recessed glazing.
    box(1.32, 1.50, 90.05, 93.88, -.17, .016, (159, 147, 128))
    box(3.00, 3.26, 90.05, 93.88, -.17, .016, (157, 145, 127))
    box(1.50, 3.00, 93.80, 93.88, -.17, .010, (145, 133, 116))
    box(1.47, 3.03, 90.05, 90.14, -.17, .045, (132, 121, 104))
    frame = (48, 48, 44)
    for left, right in ((1.49, 1.545), (2.955, 3.01)):
        box(left, right, 90.12, 93.82, -.169, -.018, frame)
    for y in (90.14, 93.77):
        box(1.53, 2.97, y, y+.052, -.169, -.019, frame)
    transoms = (91.06, 91.93)
    for y in transoms:
        box(1.53, 2.97, y-.018, y+.018, -.136, -.036, (82, 79, 71))
    for bottom, top, rgb in zip((90.18, *transoms), (*transoms, 93.785),
                                ((61, 59, 54), (56, 57, 55), (45, 48, 49))):
        box(1.525, 2.975, bottom, top, -.158, -.127, rgb)
    mesh = trimesh.util.concatenate(parts)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    return mesh


def check_attachment(mapping, host, collision, origin):
    shell = triangles(mapping, collision, origin)
    corners = np.unique(shell.reshape(-1, 3)[:, [0, 2]], axis=0)
    start = corners[np.argmin(np.linalg.norm(corners - [790.31, 562.94], axis=1))]
    end = corners[np.argmin(np.linalg.norm(corners - [807.38, 560.28], axis=1))]
    along = (end-start) / np.linalg.norm(end-start)
    outward = np.array([along[1], -along[0]])
    assert np.allclose(np.linalg.norm(end-start), 17.2757, atol=.002)

    # At three heights in the old opening, both new jambs straddle the wall face.
    # Additional tests at the head and sill verify the specific bay registration.
    stations_y = [(s, y) for s in (1.35, 3.23) for y in (91.18, 91.65, 92.22)]
    stations_y.extend([(2.10, 90.10), (2.10, 93.83)])
    stations, y = np.asarray(stations_y).T
    xy = start + stations[:, None]*along + outward*.3
    starts = np.column_stack((xy[:, 0], y, xy[:, 1]))
    directions = np.tile([-outward[0], 0, -outward[1]], (len(starts), 1))
    hits, indexes, _ = as_mesh(triangles(mapping, host, origin)).ray.intersects_location(
        starts, directions, multiple_hits=False)
    assert len(indexes) == len(set(indexes)) == len(starts)
    error = float(np.abs((hits[:, [0, 2]]-start) @ outward).max())
    assert error < .004
    return start, along, outward, {
        'visual_wall_ray_hits': len(hits),
        'wall_plane_max_error_m': error,
        'left_right_jamb_overlap_m': [.044, .054],
        'minimum_depth_into_shell_at_jambs_m': .17-error,
        'visual_host_node': host['node'],
        'collision_host_node': collision['node'],
        'collision_recipe_key': collision['key'],
        'collision_geometry_sha256': sha256(
            group_bytes(mapping, 'Geometry', collision['key'])).hexdigest(),
    }


def assert_only_edits(base, candidate, edits):
    left = right = 0
    for begin, end, replacement in [*sorted(edits), (len(base), len(base), b'')]:
        length = begin-left
        for offset in range(0, length, 4 << 20):
            size = min(4 << 20, length-offset)
            assert base[left+offset:left+offset+size] == candidate[right+offset:right+offset+size]
        target = right+length
        assert candidate[target:target+len(replacement)] == replacement
        left, right = end, target+len(replacement)
    assert right == len(candidate)


def build():
    base_path = once(BASE)
    path = OUT / 'Social Sciences Building - North Courtyard Window.rbxlx'
    origin = np.asarray(read(BASE / 'Rebuilt/geometry/manifest.json')['assembled_origin_east_up_south_m'])
    base_hash = digest(base_path)
    assert base_hash == read(BASE / 'Native payload verification.json')['sha256']
    photo_hash = digest(PHOTO)
    assert photo_hash == 'e6c93b438436fa68c298e48b0692f752acf52bb562df77ad91005626d6f7ebfb'
    with open_mapping(base_path) as base:
        first, last, original = field(base, 'manifest')
        assert read(base_path.with_name('conversion.json')) == {'place': base_path.name, **original}
        assert original['metersPerStud'] == SCALE
        rows = {row['node']: row for row in original['meshes']}
        host = rows[HOST + '-wall-finish']
        collision = rows['Collision-' + HOST]
        start, along, outward, attachment = check_attachment(base, host, collision, origin)
        mesh = window_mesh(start, along, outward, origin)
        meta = copy.deepcopy(original)
        geometry = ET.Element('Geometry')
        bounds, = pack_node(np.eye(4), mesh, {'vertex_colors': mesh.visual.vertex_colors},
                            np.zeros(3), SCALE, geometry, ET.Element('Images'), meta, NODE, None)
        row = meta['meshes'][-1]
        row['walkable'] = False
        assert not row.get('collisionProxy') and not row['maps']
        assert np.all(bounds[0] >= meta['bounds'][0]) and np.all(bounds[1] <= meta['bounds'][1])
        assert row['key'] not in {item['key'] for item in original['meshes']}
        meta['triangles'] += row['faces']
        old_layout = index_layout(layout(base))
        group, selected = old_layout[PLACEMENT]
        assert selected['wall'] == 'r11307386-0-5' and selected['feature'] == FEATURE
        assert rows['Kit-' + selected['kit']]['walkable'] is False
        changes = {PLACEMENT: ((group, selected), None)}
        scope = {
            'baseline': str(base_path), 'patch': str(path),
            'nodes': '^' + re.escape(NODE) + '$',
            'placements': '^' + re.escape(PLACEMENT) + '$',
            'key': '135-ssb-north-window',
        }
        position = folder_body(base, 'Geometry')
        layout_edits = apply_layout(base, changes)
        a, b, updated = layout_edits[0]
        assert len(layout_edits) == 1
        assert base[a:b].replace(serialized(selected) + b',', b'', 1) == updated
        new_manifest = serialized(meta)
        original_manifest = base[first:last]
        mesh_end = b'],"images":'
        old_triangle_count = b'"triangles":' + str(original['triangles']).encode()
        new_triangle_count = b'"triangles":' + str(meta['triangles']).encode()
        assert original_manifest.replace(
            mesh_end, b',' + serialized(row) + mesh_end, 1).replace(
            old_triangle_count, new_triangle_count, 1) == new_manifest
        edits = [(first, last, new_manifest), (position, position, ET.tostring(geometry[0])),
                 *layout_edits]
        try:
            write_with_edits(base, path, edits)
            with open_mapping(path) as reopened:
                assert_only_edits(base, reopened, edits)
                decoded = field(reopened, 'manifest')[2]
                assert decoded == meta
                assert decoded['bounds'] == original['bounds']
                assert decoded['images'] == original['images']
                delta = scoped_ids(old_layout, reopened, scope['placements'])
                assert delta == changes
                merge_edits, transfers, images, audit = additions(
                    copy.deepcopy(original), original, decoded, base, base, reopened, scope)
                assert not merge_edits and not images and len(transfers) == len(audit) == 1
                assert apply_layout(base, delta) == layout_edits
                native_xyz, _, _, color = columns(reopened, row)
                error = float(np.abs(native_xyz*SCALE + np.array(row['center'])*SCALE
                                     + origin - (mesh.triangles + origin)).max())
                assert error < .00001
                assert np.array_equal(color, mesh.visual.vertex_colors[mesh.faces])
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    candidate_hash = digest(path)
    scope['patch_sha256'] = candidate_hash
    cache = ROOT / '.cache'
    sources = {
        'north_entrance_photo': {
            'path': str(PHOTO), 'sha256': photo_hash,
            'url': 'https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/general/barrowsbuilding.jpg?itok=Imrg9K59',
            'observation': 'The first tall dark window to the right of the portal in the north-facing wing has a narrow frame and horizontal divisions. Adjacent matching bays provide corroboration for the horizontal bars.',
        },
        'primary_roof': str(cache / 'return-roofs-campus/r11307386-primary.npy'),
        'reference_roof': str(cache / 'return-roofs-campus/r11307386-reference.npy'),
        'survey_grade': {
            'archive': str(cache / 'worldblox/survey/raw'),
            'sample': 'Class 2 returns, stations 0.8 to 3.4 m and normal distances 0.15 to 2.6 m outside the r11307386 north wall.',
            'flights': [
                {'dataset': 'CA_AlamedaCo_3_2021', 'count': 38, 'median_m': 89.290},
                {'dataset': 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018', 'count': 12, 'median_m': 89.275},
            ],
        },
        'mapped_host': str(BASE / 'Rebuilt/geometry/manifest.json') + '#r11307386',
    }
    for name in ('primary_roof', 'reference_roof'):
        roof = Path(sources[name])
        values = np.load(roof, allow_pickle=False)[:, 2]
        sources[name] = {'path': str(roof), 'sha256': digest(roof), 'sample_cells': len(values),
                         'median_m': float(np.median(values))}
        assert abs(sources[name]['median_m'] - 94.39) < .15
    receipt = {
        'status': 'native_mesh_verified',
        'feature_id': FEATURE, 'assigned_features': ['r11307386', 'r11307387', 'r11307388'],
        'baseline': str(base_path), 'base_sha256': base_hash,
        'candidate_path': str(path), 'candidate_sha256': candidate_hash,
        'native_node': NODE,
        'recipe_keys': {'new_mesh': row['key'], 'removed_modules': [PLACEMENT],
                        'removed_module_batch': group},
        'exact_changes': {
            'geometry_added': [row],
            'geometry_removed_or_replaced': [],
            'manifest': ['meshes append one row', f"triangles increment by {row['faces']}"],
            'placement_removed': selected,
        },
        'merge_spec': scope,
        'sources': sources,
        'window_m': {'opening_width': 1.50, 'frame_bottom_source_elevation': 90.12,
                     'frame_top_source_elevation': 93.82, 'glass_recess_from_wall': .127,
                     'max_outward_projection': .045},
        'physical_contact': attachment,
        'verification': {
            'faces': row['faces'],
            'max_vertex_readback_error_m': error,
            'exact_vertex_color_readback': True,
            'byte_identical_outside_listed_edits': True,
            'walkable_and_collision_geometry_unchanged': True,
            'added_mesh_walkable': False,
            'removed_kit_walkable': False,
            'bounds_and_scale_unchanged': True,
            'image_payloads_unchanged': True,
            'merge_checked_native': {'dry_run': True, 'mesh_transfers': audit,
                                     'placement_changes': len(delta)},
            'studio_run': False,
        },
        'limitations': 'Bay station follows the existing mapped bay and the photographed portal-relative position. Window dimensions, glazing recess, the exact transom heights and colors are photo-derived estimates. LiDAR corroborates roof and grade elevations.',
    }
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['verification'], indent=2))
    print('Candidate SHA-256', candidate_hash)


if __name__ == '__main__':
    build()
