"""Add the photo-documented Calvin northwest door to the frozen V19 native place."""
from hashlib import file_digest
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import (
    additions, field, folder_body, group_bytes, open_mapping, serialized, write_with_edits,
)
from native_doe_north_portico import _native_blob, _verify_mesh
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners
from worldblox.terrain import TerrainFaces

OUT = Path(__file__).resolve().parent
CAMPUS = OUT.parents[1]
RELEASE = CAMPUS / 'ground-photo-campus-v19-verified'
SOURCE = RELEASE / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
PATCH = OUT / SOURCE.name
GEOMETRY = RELEASE / 'Rebuilt/geometry'
FROZEN = 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
HOST = 'r03_c08_w24025046_0_0_0_building'
NODE = HOST + '-north-public-portal'
KEY = '191-calvin-north-public-portal'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_blob(mapping, row):
    return _native_blob(ET.fromstring(group_bytes(mapping, 'Geometry', row['key'])))


def controls(mapping, meta):
    manifest = json.loads((GEOMETRY / 'manifest.json').read_text())
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    scale = manifest['meters_per_stud']
    assert scale == meta['metersPerStud'] == .28
    host = next(r for r in meta['meshes'] if r['node'] == HOST + '-wall-finish')
    corners = (geometry_columns(host, read_blob(mapping, host))[0] + host['center']) * scale
    flat = np.unique(corners.reshape(-1, 3), axis=0)
    # The exact V19 wall vertices around OSM main entrance 260547548.
    targets = np.array([[354.853, 67.296], [358.029, 65.387], [361.690, 64.110]])
    anchors = []
    for target in targets:
        errors = np.linalg.norm(flat[:, (0, 2)] - target, axis=1)
        assert errors.min() < .002
        anchors.append(flat[np.argmin(errors), (0, 2)])
    west, entry, east = np.array(anchors)
    halves = np.stack((entry - west, east - entry))
    axis = (halves / np.linalg.norm(halves, axis=1, keepdims=True)).mean(0)
    axis /= np.linalg.norm(axis)
    outward = np.array([axis[1], -axis[0]])
    assert outward[1] < -.8 and outward[0] < 0
    grade_points = entry + origin[[0, 2]] + np.array([.27, .5, .8])[:, None] * outward
    tile = next(t for t in manifest['tiles'] if t['id'] == 'r03_c07')
    bounds = np.array(tile['bounds_east_south_m'])
    assert np.all(grade_points > bounds[:2]) and np.all(grade_points < bounds[2:])
    surface = TerrainFaces(bounds, np.load(GEOMETRY / 'terrain/r03_c07.npy'))
    grades = surface.height(grade_points)
    assert np.ptp(grades) < .2
    return scale, origin, entry, axis, outward, grades


def portal(entry, axis, outward, grade):
    faces, colors, parts = [], [], {}

    def box(name, left, right, bottom, top, back, front, color):
        # Coordinates are metres in the doorway's right/up/outward frame.
        local = np.array([
            [left, bottom, back], [right, bottom, back], [right, top, back], [left, top, back],
            [left, bottom, front], [right, bottom, front], [right, top, front], [left, top, front],
        ])
        xy = entry + local[:, :1] * axis + local[:, 2:] * outward
        points = np.column_stack((xy[:, 0], local[:, 1] + grade, xy[:, 1]))
        quads = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
                 (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
        first = len(faces)
        for a, b, c, d in quads:
            faces.extend((points[[a, b, c]], points[[a, c, d]]))
            colors.extend([(*color, 255)] * 2)
        parts[name] = [first, len(faces)]

    concrete = (204, 198, 185)
    aluminum = (154, 151, 136)
    oak = (176, 140, 92)
    box('left pilaster', -.76, -.54, -.06, 2.91, -.20, .16, concrete)
    box('right pilaster', .54, .76, -.06, 2.91, -.20, .16, concrete)
    box('left casing', -.54, -.49, .01, 2.91, -.09, .135, aluminum)
    box('right casing', .49, .54, .01, 2.91, -.09, .135, aluminum)
    box('head casing', -.49, .49, 2.87, 2.91, -.09, .135, aluminum)
    box('threshold', -.54, .54, -.04, .025, -.11, .24, aluminum)
    box('transom glazing', -.49, .49, 2.29, 2.87, .025, .074, (118, 126, 120))
    box('transom rail', -.49, .49, 2.12, 2.29, .025, .13, (220, 217, 197))
    box('left timber stile', -.49, -.36, .025, 2.12, .025, .13, oak)
    box('right timber stile', .36, .49, .025, 2.12, .025, .13, oak)
    box('bottom timber rail', -.36, .36, .025, .22, .025, .13, oak)
    box('mid timber rail', -.36, .36, .77, .89, .025, .13, oak)
    box('top timber rail', -.36, .36, 1.99, 2.12, .025, .13, oak)
    box('lower door light', -.36, .36, .22, .77, .025, .079, (54, 64, 61))
    box('upper door light', -.36, .36, .89, 1.99, .025, .079, (77, 88, 81))
    box('pull bar', -.423, -.398, .39, 1.92, .175, .207, (102, 99, 85))
    for suffix, height in [('low', .43), ('high', 1.87)]:
        box(f'pull return {suffix}', -.423, -.398, height, height + .025, .13, .20, aluminum)
    box('opener pedestal', -1.45, -1.33, -.08, .98, .28, .39, aluminum)
    box('opener faceplate', -1.47, -1.31, .82, .99, .37, .43, (201, 199, 186))
    box('opener button', -1.43, -1.35, .86, .95, .43, .45, (48, 49, 44))
    return np.array(faces), np.array(colors, dtype=np.uint8), parts


def main():
    assert digest(SOURCE) == FROZEN
    with open_mapping(SOURCE) as baseline:
        start, end, meta = field(baseline, 'manifest')
        assert not any(row['node'] == NODE for row in meta['meshes'])
        scale, origin, entry, axis, outward, grades = controls(baseline, meta)
        assert not any(row['key'] == KEY for row in meta['meshes'])
        faces, rgba, parts = portal(entry, axis, outward, grades[0] - origin[1])
        studs = faces / scale
        center = studs.mean(axis=(0, 1))
        normal = np.cross(studs[:, 1] - studs[:, 0], studs[:, 2] - studs[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        blob, counts = pack_corners([
            (studs - center, '<f4'), (np.repeat(normal[:, None], 3, axis=1), '<f4'),
            (np.zeros((*studs.shape[:2], 2)), '<f4'), (np.repeat(rgba[:, None], 3, axis=1), 'u1'),
        ])
        row = dict(node=NODE, tile=None, key=KEY, chunk=1, center=center.tolist(),
                   counts=counts, faces=len(studs), maps={}, doubleSided=False, walkable=False)
        _verify_mesh(row, blob, meta)
        pack = ET.Element('Geometry')
        put_bytes(pack, KEY, blob)
        pos = folder_body(baseline, 'Geometry')
        old_meta = {**meta, 'meshes': list(meta['meshes'])}
        meta['meshes'].append(row)
        meta['triangles'] += row['faces']
        write_with_edits(baseline, PATCH, [(start, end, serialized(meta)),
                                          (pos, pos, ET.tostring(pack[0]))])
        spec = dict(key=KEY, baseline=str(SOURCE), patch=str(PATCH), patch_sha256=digest(PATCH),
                    nodes='^' + re.escape(NODE) + '$')
        with open_mapping(PATCH) as reopened:
            reopened_meta = field(reopened, 'manifest')[2]
            reopened_row = reopened_meta['meshes'][-1]
            reopened_blob = read_blob(reopened, reopened_row)
            _verify_mesh(reopened_row, reopened_blob, reopened_meta)
            decoded = (geometry_columns(reopened_row, reopened_blob)[0] + center) * scale
            error = float(abs(decoded - faces).max())
            assert reopened_blob == blob and error < 1e-6
            reopened_start, reopened_end, _ = field(reopened, 'manifest')
            inserted_start = folder_body(reopened, 'Geometry')
            inserted_end = inserted_start + len(group_bytes(reopened, 'Geometry', KEY))
            old_cursor = new_cursor = 0
            for old_a, old_b, new_a, new_b in sorted([
                (start, end, reopened_start, reopened_end),
                (pos, pos, inserted_start, inserted_end),
            ]):
                assert reopened[new_cursor:new_a] == baseline[old_cursor:old_a]
                old_cursor, new_cursor = old_b, new_b
            assert reopened[new_cursor:] == baseline[old_cursor:]
            _, _, _, transfer = additions({**old_meta, 'meshes': list(old_meta['meshes'])},
                                          old_meta, reopened_meta, baseline, baseline, reopened, spec)
            assert [item['node'] for item in transfer] == [NODE]
    assert digest(SOURCE) == FROZEN
    (OUT / 'conversion.json').write_text(json.dumps({'place': PATCH.name, **meta}) + '\n')
    receipt = {
        'status': 'native_mesh_verified', 'feature_id': 'w24025046', 'estimated': True,
        'base_sha256': FROZEN, 'merge_spec': spec, 'merge_transfer': transfer,
        'before': {'added_node_triangles': 0, 'description': 'North mapped entrance has stock wall and nearby sash modules only. Generic south service entry is distinct.'},
        'after': {'added_node_triangles': row['faces'], 'parts': parts,
                  'door_leaf_width_m': .98, 'door_leaf_height_m': 2.095, 'portal_height_m': 2.91,
                  'footprint_entry_east_south_m': (entry + origin[[0, 2]]).tolist(),
                  'tangent_east_south': axis.tolist(), 'outward_east_south': outward.tolist(),
                  'terrain_sample_offsets_m': [.27, .5, .8], 'terrain_sample_elevations_m': grades.tolist(),
                  'max_packed_vertex_error_m': error, 'existing_payload_bytes_changed_outside_manifest': 0},
        'observation_counts': {'ground_photos': 2, 'mapped_main_entrance_nodes': 1,
                               'native_wall_registration_vertices': 3, 'modeled_grade_samples': 3},
        'sources': {
            'university_accessibility': 'https://odac.berkeley.edu/wayfinding/campus-buildings/calvin-laboratory',
            'ground_overview': 'https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-1_0/buildings-1/Calvin-Lab-Building.jpg?itok=QaJ7AJpD',
            'doorway_closeup': 'https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-1_0/buildings-1/Calvin-Lab-Entrance.jpg?itok=m9msFIFx',
            'visitor_guide': 'https://simons.berkeley.edu/visiting/visitor-guide',
            'building_outline': 'https://www.openstreetmap.org/way/24025046',
            'north_main_entrance': 'https://www.openstreetmap.org/node/260547548',
            'south_service_entrance': 'https://www.openstreetmap.org/node/4631431332',
            'world_frame': str(GEOMETRY / 'manifest.json'),
        },
        'limitations': [
            'The photos support one timber leaf, two vertically stacked lights, a tall rectangular transom, concrete jambs, left pull, and a separate left pedestal.',
            'Uncalibrated photos provide estimated proportions, colors, and finish depth. Terrain mesh supplies approximate grade, without a surveyed threshold or local facade LiDAR fit.',
            'Closed decorative portal over the preserved shell. No cut-through, revised canopy, sign, bench, or material reflections. Studio runtime and visual check were not run.',
        ],
    }
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'triangles': row['faces'], 'grades_m': grades.tolist(), 'packed_error_m': error,
                      'patch_sha256': spec['patch_sha256']}))


if __name__ == '__main__':
    main()
