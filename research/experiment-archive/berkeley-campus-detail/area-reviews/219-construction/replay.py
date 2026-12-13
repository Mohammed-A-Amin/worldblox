"""Pack the photographed inner east lower window against Wellman's mapped south wall."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

import numpy as np

import merge_checked_native as native


HERE = Path(__file__).resolve().parent
DETAIL = HERE.parents[1]
BUILD = DETAIL / 'ground-photo-campus-v21-verified'
BASE = next(BUILD.glob('Roblox Studio/Campus/*.rbxlx'))
CANDIDATE = HERE / 'Wellman South Rotunda East Window.rbxlx'
BASE_SHA = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
HOST = 'r01_c02_w24025041_0_0_0_building'
NODE = HOST + '-south-rotunda-inner-east-window'
PLACEMENT = 'facade-w24025041-0-8-0-0'
KEY = 'wellman_rotunda_inner_east_window'
ENTRY = runpy.run_path(str(HERE.parent / '104-construction/replay.py'))
APEX, SHOULDER, EAST_RETURN = np.array([
    [373.62916447, 270.60350067],
    [379.23382439, 268.97188522],
    [383.03478134, 264.55432083],
])
PHOTO = HERE.parent / '196-construction'


def unpack(mapping, key):
    block = native.group_bytes(mapping, 'Geometry', key)
    return base64.b64decode(b''.join(re.findall(rb'<string name="Value">([^<]*)</string>', block)), validate=True)


def window_mesh(center, sill, width, height, along, outward):
    faces = []
    colors = []

    def quad(points, color):
        mapped = []
        for station, y, depth in points:
            east, south = APEX + (center + station) * along + depth * outward
            mapped.append((east, sill + y, south))
        for indices in ((0, 1, 2), (0, 2, 3)):
            faces.append([mapped[index] for index in indices])
            colors.append(color)

    def panel(left, right, bottom, top, depth, color):
        quad([(left, bottom, depth), (right, bottom, depth),
              (right, top, depth), (left, top, depth)], color)

    half = width / 2
    stone = (184, 176, 159, 255)
    return_stone = (131, 128, 114, 255)
    sash = (65, 70, 62, 255)
    glass = (38, 44, 43, 255)
    frame = .10
    face = .15
    pane = .025
    # The shell stays solid. The narrow stone returns give the dark sash a visible setback.
    panel(-half, half, 0, height, pane, sash)
    panel(-half + .065, half - .065, .066, height - .066, .033, glass)
    for outside, inside in ((-half - frame, -half), (half + frame, half)):
        panel(*sorted((outside, inside)), -.09, height + frame, face, stone)
        quad([(inside, 0, face), (inside, height, face),
              (inside, height, pane), (inside, 0, pane)], return_stone)
        quad([(outside, -.09, .001), (outside, height + frame, .001),
              (outside, height + frame, face), (outside, -.09, face)], stone)
    panel(-half, half, height, height + frame, face, stone)
    panel(-half, half, -.09, 0, face, stone)
    for y, depth in ((0, .001), (height, pane)):
        quad([(-half, y, face), (half, y, face),
              (half, y, depth), (-half, y, depth)], return_stone)
    for y in (-.09, height + frame):
        quad([(-half, y, .001), (half, y, .001),
              (half, y, face), (-half, y, face)], stone)
    return np.array(faces), np.array(colors, dtype='u1')


def run():
    assert native.checksum(BASE) == BASE_SHA
    geo = native.read(BUILD / 'Rebuilt/geometry/manifest.json')
    origin = np.asarray(geo['assembled_origin_east_up_south_m'])
    scale = geo['meters_per_stud']
    assert scale == ENTRY['SCALE'] and np.array_equal(origin, ENTRY['ORIGIN'])
    along = SHOULDER - APEX
    chord_length = float(np.linalg.norm(along))
    along /= chord_length
    outward = np.array([-along[1], along[0]])

    # In the frontal reference (700 x 515), the arch center is x=358, the east
    # silhouette x=580, and the inner east opening spans about x=457 to 491.
    # Use the apex-to-east-return span as the horizontal scale, with a chord
    # correction. The vertical measurements are approximate frontal proportions.
    meters_per_pixel = (EAST_RETURN[0] - APEX[0]) / (580 - 358)
    photo_center = (474 - 358) * meters_per_pixel / along[0]
    width = (491 - 457) * meters_per_pixel / along[0]
    # Keep the jamb on the inner chord of the coarse native footprint.
    center = min(photo_center, chord_length - width / 2 - .18)
    entry_sill = native.read(HERE.parent / '104-construction/receipt.json')['terrain_threshold_navd88_m']
    sill = entry_sill + (456 - 391) * meters_per_pixel
    height = (391 - 343) * meters_per_pixel
    assert center + width / 2 + .10 < chord_length
    triangles, colors = window_mesh(center, sill, width, height, along, outward)
    assert triangles[:, :, 0].min() > 376.709 + .5  # V21 entry relief's east bound
    packed, position, counts = ENTRY['encode'](triangles, colors)
    patch = dict(node=NODE, tile=None, key=KEY, chunk=1, center=position, counts=counts,
                 faces=len(triangles), maps={}, doubleSided=True, walkable=False)
    data = base64.b64encode(packed)
    group = (native.FOLDER + KEY.encode() + native.NAME_END + b'</Properties>'
             + native.STRING + b'00000' + native.NAME_END + native.VALUE
             + data + native.NAME_END + b'</Properties>' + native.END + native.END)
    assert len(data) < 65536

    spec = dict(key='219-wellman-south-rotunda-east-window', baseline=str(BASE),
                patch=str(CANDIDATE), nodes='^' + re.escape(NODE) + '$',
                placements='^' + re.escape(PLACEMENT) + '$')
    with native.open_mapping(BASE) as source:
        start, end, baseline = native.field(source, 'manifest')
        collision, = (row for row in baseline['meshes'] if row['node'] == 'Collision-' + HOST)
        vertices = np.frombuffer(unpack(source, collision['key']), dtype='<f4',
                                 count=collision['counts'][0] * 3).reshape(-1, 3)
        footprint = ((vertices + collision['center']) * scale + origin)[:, [0, 2]]
        for control in (APEX, SHOULDER, EAST_RETURN):
            assert np.linalg.norm(footprint - control, axis=1).min() < 1e-5
        layouts = native.index_layout(native.layout(source))
        old = layouts[PLACEMENT]
        assert old[1]['kit'] == 'Inset-Ribbon' and old[1]['wall'] == 'w24025041-0-8'
        assert all(row['node'] != NODE for row in baseline['meshes'])
        edited = {**baseline, 'meshes': [*baseline['meshes'], patch],
                  'triangles': baseline['triangles'] + len(triangles)}
        insertion = native.folder_body(source, 'Geometry')
        edits = [(start, end, native.serialized(edited)), (insertion, insertion, group)]
        edits.extend(native.apply_layout(source, {PLACEMENT: (old, None)}))
        native.write_with_edits(source, CANDIDATE, edits)
        with native.open_mapping(CANDIDATE) as result:
            assert native.field(result, 'manifest')[2] == edited
            assert native.scoped_ids(layouts, result, spec['placements']) == {PLACEMENT: (old, None)}
            _, blocks, images, transfer = native.additions(
                dict(baseline, meshes=list(baseline['meshes'])), baseline, edited,
                source, source, result, spec)
            assert len(blocks) == len(transfer) == 1 and not images
            decoded = (ENTRY['arrays'](patch, unpack(result, KEY))[0] + position) * scale + origin
            assert np.allclose(decoded, triangles, atol=1e-5, rtol=0)
            # Compare every untouched XML span, including all existing Geometry and Images groups.
            offset = 0
            cursor = 0
            for a, b, replacement in sorted(edits):
                for i in range(cursor, a, 4 << 20):
                    end = min(a, i + (4 << 20))
                    assert source[i:end] == result[i + offset:end + offset]
                assert result[a + offset:a + offset + len(replacement)] == replacement
                offset += len(replacement) - (b - a)
                cursor = b
            for i in range(cursor, len(source), 4 << 20):
                end = min(len(source), i + (4 << 20))
                assert source[i:end] == result[i + offset:end + offset]
            assert len(result) == len(source) + offset
    (HERE / 'conversion.json').write_text(json.dumps({'place': CANDIDATE.name, **edited}, indent=2) + '\n')
    spec['patch_sha256'] = native.checksum(CANDIDATE)
    receipt = {
        'status': 'passed',
        'baseline_sha256': BASE_SHA,
        'feature_id': 'w24025041',
        'scope': 'First-floor window immediately east of the south rotunda arch',
        'merge_spec': spec,
        'geometry': {
            'chord_east_south_m': [APEX.tolist(), SHOULDER.tolist()],
            'east_return_east_south_m': EAST_RETURN.tolist(),
            'center_east_south_m': (APEX + center * along).tolist(),
            'center_shift_from_photo_estimate_m': center - photo_center,
            'opening_width_m': width, 'opening_height_m': height, 'sill_navd88_m': sill,
            'arch_threshold_navd88_m': entry_sill,
            'face_depth_from_shell_m': .15,
            'triangles': patch['faces'], 'walkable': False,
        },
        'source_photos': [
            {'path': str(PHOTO / 'noehill.jpg'), 'sha256': native.checksum(PHOTO / 'noehill.jpg'),
             'url': 'https://noehill.com/alameda/nat1982004653.asp',
             'observations': 'Frontal ratios in the 700 x 515 image locate the first window east of the arch and estimate its width, sill and head.'},
            {'path': str(PHOTO / 'wellman-04.jpg'), 'sha256': native.checksum(PHOTO / 'wellman-04.jpg'),
             'url': 'https://commons.wikimedia.org/wiki/File:Berkeley_Wellman_Hall_04.jpg',
             'observations': 'Oblique view shows the dark sash, plain stone return and position between the entry and the farther east openings.'},
        ],
        'verification': {'preserved_geometry_groups': len(baseline['meshes']),
                         'out_of_scope_xml_byte_identical': True,
                         'scoped_merge_dry_run': transfer,
                         'native_vertex_readback_tolerance_m': 1e-5},
        'limits': 'Window dimensions are photo-proportioned and the 0.15 m relief is a modeling allowance. The existing solid wall and collision proxy remain in use. Studio playback was outside scope.',
    }
    (HERE / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['geometry'], indent=2))


if __name__ == '__main__':
    run()
