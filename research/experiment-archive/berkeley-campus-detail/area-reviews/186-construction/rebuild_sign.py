"""Rebuild the east-wall O'Brien Hall lettering from the frozen V19 campus."""
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union
import trimesh

from benchmark_native import children_by_name, geometry_columns
from merge_checked_native import field, folder_body, group_bytes, index_layout, layout, open_mapping, scoped_ids, serialized, write_with_edits
from native_doe_north_portico import _native_blob, _verify_mesh
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

CAMPUS = Path('build/berkeley-campus-detail').resolve()
OUTPUT = Path(__file__).resolve().parent
V19 = CAMPUS / 'ground-photo-campus-v19-verified'
BASE = V19 / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
BASE_HASH = 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
PATCH = OUTPUT / 'O’Brien Hall - East Wall Lettering.rbxlx'
NODE = 'r00_c04_w24025434_0_0_0_building-east-wall-lettering'
WALL = 'r00_c04_w24025434_0_0_0_building-wall-finish'
EDGE = 'w24025434-e0002'
MANIFEST = V19 / 'Rebuilt/geometry/manifest.json'
CONTROLS = Path('build/wall-observability/edges.json').resolve()
PHOTO_INDEX = CAMPUS / 'accessibility-photos/receipt.json'
GLYPHS = {
    'O': [[(.2, 0), (.8, 0), (1, .18), (1, .82), (.8, 1), (.2, 1), (0, .82), (0, .18), (.2, 0)]],
    'B': [[(0, 0), (0, 1), (.73, 1), (.95, .85), (.95, .65), (.73, .51), (0, .51)],
          [(.73, .51), (1, .36), (1, .15), (.77, 0), (0, 0)]],
    'R': [[(0, 0), (0, 1), (.75, 1), (1, .84), (1, .67), (.75, .51), (0, .51)],
          [(.48, .51), (1, 0)]],
    'I': [[(.5, 0), (.5, 1)]],
    'E': [[(1, 0), (0, 0), (0, 1), (1, 1)], [(0, .51), (.88, .51)]],
    'N': [[(0, 0), (0, 1), (1, 0), (1, 1)]],
    'H': [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, .51), (1, .51)]],
    'A': [[(0, 0), (.5, 1), (1, 0)], [(.22, .42), (.78, .42)]],
    'L': [[(0, 1), (0, 0), (1, 0)]],
}



def load_json(path):
    return json.loads(path.read_bytes())


def blob(mapping, key):
    return _native_blob(ET.fromstring(group_bytes(mapping, 'Geometry', key)))


def surfaces(mapping, rows, origin, scale):
    triangles = np.concatenate([
        (geometry_columns(row, blob(mapping, row['key']))[0] + row['center']) * scale + origin
        for row in rows
    ])
    return trimesh.Trimesh(vertices=triangles.reshape(-1, 3),
                           faces=np.arange(triangles.size // 3).reshape(-1, 3), process=False)


def on_edge(edge, station, elevation, depth=0):
    east, south = np.array(edge['start']) + station * np.array(edge['axis']) + depth * np.array(edge['outward'])
    return np.array([east, elevation, south])


def letter_mesh():
    glyphs = []
    cursor = 0
    for letter in 'OBRIEN HALL':
        if letter == ' ':
            cursor += .075
            continue
        width = .038 if letter == 'I' else .081
        strokes = [LineString([(cursor + x * width, y * .14) for x, y in line])
                   for line in GLYPHS[letter]]
        outline = unary_union([stroke.buffer(.010, quad_segs=2, cap_style='flat',
                                             join_style='bevel') for stroke in strokes])
        glyph = trimesh.creation.extrude_polygon(outline, .022, engine='earcut')
        glyphs.append(glyph)
        cursor += width + .025
    mesh = trimesh.util.concatenate(glyphs)
    mesh.apply_translation([-(mesh.bounds[0, 0] + mesh.bounds[1, 0]) / 2, 0, -.005])
    mesh.visual.vertex_colors = [42, 40, 34, 255]
    return mesh


def front_depth(host, edge, normal, station, elevation):
    anchor = on_edge(edge, station, elevation)
    hits = host.ray.intersects_location([anchor + .5 * normal], [-normal])[0]
    if not len(hits):
        raise ValueError('Lettering probe missed the V19 wall')
    return float(max((hits - anchor) @ normal))


def main():
    assert checksum(BASE) == BASE_HASH
    manifest = load_json(MANIFEST)
    origin, scale = np.array(manifest['assembled_origin_east_up_south_m']), manifest['meters_per_stud']
    edge = load_json(CONTROLS)['features'][EDGE]
    normal = on_edge(edge, 0, 0, 1) - on_edge(edge, 0, 0)
    right = on_edge(edge, -1, 0) - on_edge(edge, 0, 0)
    station = edge['length_m'] - 1.55
    name_mesh = letter_mesh()
    with open_mapping(BASE) as frozen:
        start, end, metadata = field(frozen, 'manifest')
        host = surfaces(frozen, [r for r in metadata['meshes'] if r['node'] == WALL], origin, scale)
        ground = surfaces(frozen, [r for r in metadata['meshes'] if r['node'] == 'r00_c04_ground'], origin, scale)
        ground_probe = on_edge(edge, station, 135, 0.6)
        hits = ground.ray.intersects_location([ground_probe], [[0, -1, 0]])[0]
        grade = float(max(hits[:, 1]))
        elevation = grade + 1.65
        depth = front_depth(host, edge, normal, station, elevation)
        samples = [front_depth(host, edge, normal, station - x, elevation + y)
                   for x in np.linspace(*name_mesh.bounds[:, 0], 11)
                   for y in np.linspace(*name_mesh.bounds[:, 1], 3)]
        assert max(abs(x - depth) for x in samples) < .002
        assert name_mesh.is_watertight
        transform = np.eye(4)
        transform[:3, :3] = np.column_stack([right, [0, 1, 0], normal])
        transform[:3, 3] = on_edge(edge, station, elevation, depth) - origin
        _, _, geometry, images, staged = preview_document('O’Brien Hall wall lettering', scale)
        pack_node(transform, name_mesh, {'vertex_colors': name_mesh.visual.vertex_colors},
                  np.zeros(3), scale, geometry, images, staged, NODE, None)
        row, = staged['meshes']
        packed = _native_blob(children_by_name(geometry)[row['key']])
        row.update(key='obrien-east-wall-lettering', walkable=False)
        _verify_mesh(row, packed, metadata)
        packed_folder = ET.Element('Folder')
        put_bytes(packed_folder, row['key'], packed)
        insertion = folder_body(frozen, 'Geometry')
        assert all(r['key'] != row['key'] and r['node'] != NODE for r in metadata['meshes'])
        before_count = len(metadata['meshes'])
        metadata['meshes'].append(row)
        metadata['triangles'] += row['faces']
        edits = [(start, end, serialized(metadata)),
                 (insertion, insertion, ET.tostring(packed_folder[0]))]
        write_with_edits(frozen, PATCH, edits)

        root = ET.parse(PATCH).getroot()
        storage = children_by_name(root)['ReplicatedStorage']
        preview = children_by_name(children_by_name(storage)['WorldbloxPreview'])
        copied = json.loads(preview['manifest'].findtext('Properties/string[@name="Value"]'))
        assert copied == metadata
        reopened = _native_blob(children_by_name(preview['Geometry'])[row['key']])
        _verify_mesh(row, reopened, copied)
        actual = (geometry_columns(row, reopened)[0] + row['center']) * scale
        expected = trimesh.transform_points(name_mesh.triangles.reshape(-1, 3), transform).reshape(-1, 3, 3)
        max_position_delta = float(np.max(np.abs(actual - expected)))
        assert max_position_delta < 3e-5
        with open_mapping(PATCH) as candidate:
            assert not scoped_ids(index_layout(layout(frozen)), candidate, None)
            assert verify_unchanged_bytes(frozen, candidate, edits)
    assert checksum(BASE) == BASE_HASH
    patch_hash = checksum(PATCH)
    photos = [photo for photo in load_json(PHOTO_INDEX)['photos']
              if photo['file'] in {'0bf15be457a21ae480.jpg', '1ec10337836510153b.jpg'}]
    for photo in photos:
        assert checksum(CAMPUS / 'accessibility-photos' / photo['file']) == photo['replay_image_sha256']
    receipt = {
        'status': 'native_mesh_verified',
        'feature_id': 'w24025434',
        'baseline': str(BASE),
        'base_sha256': BASE_HASH,
        'candidate_path': str(PATCH),
        'candidate_sha256': patch_hash,
        'native_node': NODE,
        'changed_nodes': [row],
        'merge_spec': {'key': '186-obrien-hall', 'baseline': str(BASE),
                       'patch': str(PATCH), 'patch_sha256': patch_hash, 'nodes': '^' + re.escape(NODE) + '$'},
        'before': {'lettering_meshes': 0, 'total_mesh_chunks': before_count},
        'after': {'lettering_meshes': 1, 'glyph_count': 10, 'total_mesh_chunks': before_count + 1,
                  'lettering_triangles': row['faces'], 'noncolliding': True,
                  'width_height_depth_m': name_mesh.extents.tolist(),
                  'ground_elevation_m': grade, 'glyph_origin_elevation_m': elevation, 'edge_station_m': station,
                  'wall_depth_from_control_m': depth,
                  'wall_probe_depth_range_m': [min(samples), max(samples)]},
        'observations': {'public_ground_photos': 2, 'photos_resolving_lettering': 1,
                         'wall_plane_probes': len(samples), 'terrain_rays': 1},
        'sources': {'official_page': 'https://odac.berkeley.edu/wayfinding/campus-buildings/obrien-hall',
                    'photos': photos, 'map': 'https://www.openstreetmap.org/way/24025434',
                    'wall_control': {'file': str(CONTROLS), 'edge': EDGE, 'sha256': checksum(CONTROLS)},
                    'geometry_manifest': {'file': str(MANIFEST), 'sha256': checksum(MANIFEST)}},
        'verification': {'packed_place_xml_reopened': True, 'packed_mesh_decoded': True,
                         'max_decoded_position_delta_m': max_position_delta,
                         'original_mesh_groups_byte_identical': before_count,
                         'facade_placement_edits': 0, 'studio_test_run': False},
        'limitations': ['Only one photograph resolves the lettering. Exact font and punctuation are unresolved.',
                        'Letter size, dark finish, standoff, offset from the southeast corner and height above grade are estimates.',
                        'Map and native ray probes constrain the host, not the photograph’s scale.',
                        'The adjacent glazed entrance belongs to the separately modeled breezeway.'],
    }
    (OUTPUT / 'receipt.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n')
    print(PATCH, patch_hash, row['faces'], max_position_delta)


def verify_unchanged_bytes(frozen, candidate, edits):
    cursor, shift = 0, 0
    for start, end, replacement in sorted([*edits, (len(frozen), len(frozen), b'')]):
        for offset in range(cursor, start, 4 << 20):
            stop = min(start, offset + (4 << 20))
            if frozen[offset:stop] != candidate[offset + shift:stop + shift]:
                return False
        target = start + shift
        if candidate[target:target + len(replacement)] != replacement:
            return False
        shift += len(replacement) - (end - start)
        cursor = end
    return len(frozen) + shift == len(candidate)


if __name__ == '__main__':
    main()
