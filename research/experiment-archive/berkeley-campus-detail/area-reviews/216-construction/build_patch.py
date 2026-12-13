"""Pack and verify the photographed LIBRARY inscription above the Doe south portal."""
from hashlib import file_digest
import json
import re
from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union
import trimesh

from benchmark_native import children_by_name, geometry_columns
from merge_checked_native import additions, field, folder_body, group_bytes, open_mapping, serialized, write_with_edits
from native_doe_north_portico import _native_blob, _verify_mesh
from probe import ANNEX, AXIS, BASE, MANIFEST, NORMAL, ORIGIN, OUT, SCALE, WEST, WIDTH, anchor, hits, nodes, triangles, wall_depth
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

FROZEN = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
KEY = '216-doe-south-library-inscription'
NODE = 'r02_c04_r21101411_south_portal_library_inscription'
PATCH = OUT / 'Doe Library - South Portal Inscription.rbxlx'
PHOTO = 'https://odac.berkeley.edu/sites/default/files/styles/openberkeley_widgets_spotlight_full/public/buildings-1_0/buildings-1/Bancroft-Library-Entrance-Side.jpg?itok=BG513GNg'
GLYPHS = {
    'L': [[(0, 1), (0, 0), (1, 0)]],
    'I': [[(.5, 0), (.5, 1)]],
    'B': [[(0, 0), (0, 1), (.72, 1), (.96, .83), (.96, .65), (.72, .51), (0, .51)],
          [(.72, .51), (1, .36), (1, .16), (.72, 0), (0, 0)]],
    'R': [[(0, 0), (0, 1), (.72, 1), (.98, .83), (.98, .65), (.72, .51), (0, .51)],
          [(.48, .51), (1, 0)]],
    'A': [[(0, 0), (.5, 1), (1, 0)], [(.23, .42), (.77, .42)]],
    'Y': [[(0, 1), (.5, .49), (1, 1)], [(.5, .49), (.5, 0)]],
}

def digest(path):
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()

def lettering():
    glyphs = []
    cursor = 0.
    for char in 'LIBRARY':
        width = .043 if char == 'I' else .078
        lines = [LineString([(cursor + x * width, y * .132) for x, y in stroke])
                 for stroke in GLYPHS[char]]
        outline = unary_union([line.buffer(.006, cap_style='flat', join_style='bevel')
                               for line in lines])
        glyphs.append(trimesh.creation.extrude_polygon(outline, .017, engine='earcut'))
        cursor += width + .037
    mesh = trimesh.util.concatenate(glyphs)
    mesh.apply_translation([-mesh.bounds[:, 0].mean(), -mesh.bounds[:, 1].mean(), -.006])
    mesh.visual.vertex_colors = [99, 94, 82, 255]
    assert mesh.is_watertight
    return mesh

def assert_unchanged(base, candidate, edits):
    cursor = delta = 0
    for lo, hi, replacement in sorted(edits + [(len(base), len(base), b'')]):
        for i in range(cursor, lo, 4 << 20):
            end = min(lo, i + (4 << 20))
            assert base[i:end] == candidate[i+delta:end+delta]
        assert candidate[lo+delta:lo+delta+len(replacement)] == replacement
        cursor = hi
        delta += len(replacement) - (hi-lo)
    assert len(candidate) == len(base) + delta

def main():
    assert digest(BASE) == FROZEN
    mesh = lettering()
    station = float((nodes['9336406082'] - WEST) @ AXIS)
    with open_mapping(BASE) as base:
        lo, hi, original = field(base, 'manifest')
        wall, = [triangles(base, row) for row in original['meshes'] if row['node'] == ANNEX]
        terrain = np.concatenate([triangles(base, row) for row in original['meshes']
                                  if row['key'] in ('mesh_02752', 'mesh_02753')])
        grade = float(130 - hits(terrain, anchor(station, 130, .3), [0, -1, 0])[0])
        height = grade + 3.66
        wall_samples = [float(wall_depth(wall, s, y)[0])
                        for s in station + np.linspace(*mesh.bounds[:, 0], 13)
                        for y in height + np.linspace(*mesh.bounds[:, 1], 3)]
        assert max(wall_samples) - min(wall_samples) < .002
        depth = float(np.median(wall_samples))
        transform = np.eye(4)
        transform[:3, :3] = np.column_stack([np.insert(AXIS, 1, 0), [0, 1, 0], np.insert(NORMAL, 1, 0)])
        transform[:3, 3] = anchor(station, height, depth) - ORIGIN
        _, _, geometry, images, provisional = preview_document(PATCH.stem, SCALE)
        pack_node(transform, mesh, {'vertex_colors': mesh.visual.vertex_colors},
                  np.zeros(3), SCALE, geometry, images, provisional, NODE, 'r02_c04')
        row, = provisional['meshes']
        raw = _native_blob(children_by_name(geometry)[row['key']])
        row.update(key='doe-south-library-inscription', walkable=False)
        _verify_mesh(row, raw, original)
        folder = ET.Element('Folder')
        put_bytes(folder, row['key'], raw)
        after = {**original, 'meshes': [*original['meshes'], row],
                 'triangles': original['triangles'] + row['faces']}
        insertion = folder_body(base, 'Geometry')
        edits = [(lo, hi, serialized(after)), (insertion, insertion, ET.tostring(folder[0]))]
        write_with_edits(base, PATCH, edits)
        spec = dict(key=KEY, baseline=str(BASE), patch=str(PATCH), patch_sha256=digest(PATCH),
                    nodes='^' + re.escape(NODE) + '$')
        with open_mapping(PATCH) as candidate:
            assert_unchanged(base, candidate, edits)
            _, _, packed = field(candidate, 'manifest')
            assert packed == after
            decoded_raw = _native_blob(ET.fromstring(group_bytes(candidate, 'Geometry', row['key'])))
            assert decoded_raw == raw
            actual, _, _, colors = geometry_columns(row, decoded_raw)
            world = (actual + row['center']) * SCALE
            expected = trimesh.transform_points(mesh.triangles.reshape(-1, 3), transform).reshape(-1, 3, 3)
            if np.linalg.det(transform[:3, :3]) < 0:
                expected = expected[:, ::-1]
            error = float(np.max(np.abs(world - expected)))
            assert error < 1e-5
            assert np.all(colors == mesh.visual.vertex_colors[0])
            transfers = additions({**original, 'meshes': original['meshes'].copy()},
                                  original, packed, base, base, candidate, spec)[3]
            assert [transfer['node'] for transfer in transfers] == [NODE]
    assert digest(BASE) == FROZEN
    receipt = {
        'status': 'native_mesh_verified',
        'feature_id': 'r21101411',
        'host_node': ANNEX,
        'baseline_sha256': FROZEN,
        'merge_spec': spec,
        'merge_transfer': transfers,
        'sources': {
            'access_photo': PHOTO, 'photo_sha256': digest(OUT / 'south-door.jpg'),
            'floor_plan': 'https://live-lib-d9.pantheon.berkeley.edu/sites/default/files/doe-floorplan-1.pdf',
            'campanile_way_photo_5': 'https://newspack-berkeleyside-cityside.s3.amazonaws.com/wp-content/uploads/2018/06/2018-06-12-Item-48-Landmarks-Preservation-Commission.pdf#page=81',
            'mapped_south_entrance': 'https://www.openstreetmap.org/node/9336406082',
            'annex_wall': 'https://www.openstreetmap.org/way/24024508',
            'coordinate_manifest': str(MANIFEST),
        },
        'geometry': {'text': 'LIBRARY', 'glyphs': 7, 'mesh_triangles': row['faces'],
                     'connector_width_m': WIDTH, 'station_m_from_west_corner': station,
                     'native_approach_elevation_m': grade, 'modeled_inscription_center_elevation_m': height,
                     'width_height_depth_m': mesh.extents.tolist(), 'wall_probe_count': len(wall_samples),
                     'wall_depth_range_m': [min(wall_samples), max(wall_samples)],
                     'max_native_vertex_error_m': error, 'existing_mesh_groups_byte_identical': len(original['meshes']),
                     'collision_or_placement_edits': 0},
        'limits': ['Letter profiles, size, color, projection and mounting height are photo-derived approximations.',
                   'Native approach grade is a V21 surface measurement, not a field survey of the threshold.',
                   'Held the three door bays and entrance walking route. Photo and plan do not resolve door setback or the approach-to-threshold cross-section.',
                   'Offline native verification only.'],
    }
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['geometry'], indent=2))

if __name__ == '__main__':
    main()
