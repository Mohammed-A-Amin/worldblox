"""Open the covered passage between the existing photo-fit GPB columns."""
from hashlib import file_digest
import json
import re
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import additions, field, open_mapping, packed_group, serialized, write_with_edits
from native_doe_north_portico import _native_blob, _verify_mesh
from probe import ANCHOR, AXIS, BASE, HOST, OUT, readback
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

FROZEN = '45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94'
NODE = HOST + '-south-photo-elevation'
PATCH = OUT / 'Genetics and Plant Biology - South Passage.rbxlx'
KEY = '195-genetics-south-passage'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def station(x):
    """Reuse the prior south photo perspective calibration."""
    return 48.98641488111271 * (1 - (x - 42) / (x + 1450) * 2247 / 755)


def split_backing(row, blob, origin, scale):
    positions, *attributes = geometry_columns(row, blob)
    world = (positions + row['center']) * scale
    points = world[:, :, (0, 2)] + np.array(origin)[[0, 2]] - ANCHOR
    stations = points @ AXIS
    depths = points @ np.array([AXIS[1], -AXIS[0]])
    selected = np.flatnonzero(
        np.all(np.isclose(depths, .025, atol=1e-4), axis=1)
        & np.all(np.isclose(world[:, :, 1], 18.6, atol=1e-4)
                 | np.isclose(world[:, :, 1], 22.972857849808243, atol=1e-4), axis=1)
        & np.all(np.isclose(stations, station(471), atol=1e-4)
                 | np.isclose(stations, station(225), atol=1e-4), axis=1)
    )
    assert selected.size == 2
    # Match the opening to the inboard faces of the existing photo-fit columns.
    opening = (station(385) + .24, station(297) - .24)
    side_rows = []
    for left_side, boundary in ((True, opening[0]), (False, opening[1])):
        original = stations[selected]
        replace = original > boundary if left_side else original < boundary
        studs = positions[selected].astype('float64')
        studs[:, :, (0, 2)] += np.where(replace, boundary - original, 0)[..., None] * AXIS / scale
        side_rows.append(studs)
    keep = np.ones(len(positions), dtype=bool)
    keep[selected] = False
    columns = [np.concatenate((positions[keep], *side_rows))]
    columns.extend(np.concatenate((array[keep], array[selected], array[selected])) for array in attributes)
    packed, counts = pack_corners(list(zip(columns, ('<f4', '<f4', '<f4', 'u1'))))
    return columns, packed, counts, opening, selected.tolist()


def main():
    assert digest(BASE) == FROZEN
    before = readback(BASE)
    scale = before['scale']
    with open_mapping(BASE) as base:
        start, end, meta = field(base, 'manifest')
        old_meta = {**meta, 'meshes': list(meta['meshes'])}
        index, = [i for i, row in enumerate(meta['meshes']) if row['node'] == NODE]
        old = meta['meshes'][index]
        lo, hi = packed_group(base, 'Geometry', old['key'])
        original = _native_blob(ET.fromstring(base[lo:hi]))
        columns, blob, counts, opening, replaced = split_backing(
            old, original, before['origin_east_up_south_m'], scale)
        new = {**old, 'counts': counts, 'faces': len(columns[0])}
        pack = ET.Element('Geometry')
        put_bytes(pack, new['key'], blob)
        meta['meshes'][index] = new
        meta['triangles'] += new['faces'] - old['faces']
        _verify_mesh(new, blob, meta)
        write_with_edits(base, PATCH, [(start, end, serialized(meta)), (lo, hi, ET.tostring(pack[0]))])
        spec = dict(key=KEY, baseline=str(BASE), patch=str(PATCH), patch_sha256=digest(PATCH),
                    nodes='^' + re.escape(NODE) + '$')
        with open_mapping(PATCH) as patched:
            pstart, pend, packed_meta = field(patched, 'manifest')
            plo, phi = packed_group(patched, 'Geometry', new['key'])
            old_cursor = new_cursor = 0
            for a, b, c, d in sorted([(start, end, pstart, pend), (lo, hi, plo, phi)]):
                assert base[old_cursor:a] == patched[new_cursor:c]
                old_cursor, new_cursor = b, d
            assert base[old_cursor:] == patched[new_cursor:]
            packed_blob = _native_blob(ET.fromstring(patched[plo:phi]))
            assert packed_blob == blob
            decoded = geometry_columns(new, packed_blob)
            error_m = float(np.max(np.abs(decoded[0] - columns[0]))) * scale
            assert error_m < .00001
            assert all(np.array_equal(actual, planned) for actual, planned in zip(decoded[1:], columns[1:]))
            transfer = additions({**old_meta, 'meshes': list(old_meta['meshes'])},
                                 old_meta, packed_meta, base, base, patched, spec)[3]
            assert [entry['node'] for entry in transfer] == [NODE]
    after = readback(PATCH)
    assert all(before['meshes'][name] == info for name, info in after['meshes'].items() if name != NODE)
    old_hits = before['meshes'][NODE]['hits_from_1m_south_at_local_y_m']
    new_hits = after['meshes'][NODE]['hits_from_1m_south_at_local_y_m']
    eye_heights = ('19.6', '20.2', '20.7', '21.1')
    assert all(old_hits[h] and not new_hits[h] for h in eye_heights)
    assert old_hits['18.6'] == new_hits['18.6']
    assert digest(BASE) == FROZEN
    (OUT / 'conversion.json').write_text(json.dumps({'place': PATCH.name, **meta}) + '\n')
    (OUT / 'patch-readback.json').write_text(json.dumps(after, indent=2) + '\n')
    receipt = {
        'status': 'native_mesh_verified',
        'feature_id': 'w24024685',
        'base_sha256': FROZEN,
        'merge_spec': spec,
        'merge_transfer': transfer,
        'description': 'Exposed V20’s covered passage by opening the flat dark backing between the south columns. Backing behind the flanking glazing was retained.',
        'geometry': {
            'old_faces': old['faces'], 'new_faces': new['faces'],
            'original_backing_faces_replaced_zero_based': replaced,
            'clear_station_limits_m': opening, 'clear_width_at_panel_m': opening[1] - opening[0],
            'panel_base_head_local_y_m': [18.6, 22.972857849808243],
            'panel_outward_depth_m': .025,
            'max_native_vertex_error_m': error_m,
            'old_centerline_hits_m': old_hits, 'new_centerline_hits_m': new_hits,
            'baseline_full_readback': 'baseline-readback.json', 'patch_full_readback': 'patch-readback.json',
        },
        'sources': {
            'uc_berkeley_accessibility_photo_and_courtyard': 'https://dac.berkeley.edu/wayfinding/campus-buildings/genetics-plant-biology',
            'uc_berkeley_campus_map_and_terrace_photo': 'https://www.berkeley.edu/map/genetics-and-plant-biology/',
            'south_photo_registration_and_terrace_heights': '../101-construction/receipt.json',
            'osm_covered_pedestrian_centerline': 'https://www.openstreetmap.org/way/25932424',
            'osm_snapshot': 'osm-passage.xml',
            'frozen_world_frame_and_passage_length': str(BASE.parents[2] / 'Rebuilt/geometry/manifest.json'),
        },
        'checks': [
            'Matched frozen V20 SHA-256 before and after export.',
            'Byte-compared all XML outside the manifest and one packed Geometry group.',
            'Decoded the replacement group and verified attributes, face count, and vertex error.',
            'Dry-ran the merge helper and matched exactly one node and one chunk.',
            'Four previously obstructed fixed-height rays now clear all tested building meshes along the mapped centerline. The threshold-height ray still meets the same sill-level face.',
        ],
        'limits': [
            'Opening width is inherited from prior photo registration and is not a survey measurement.',
            'The release manifest records 28.38 m of covered route and an estimated 2.8 m ceiling. Existing interior, threshold, route surfacing, and north exit geometry were reused.',
            'Checks cover packed building geometry and centerline sightlines. No Studio runtime, avatar traversal or collision test was run.',
        ],
    }
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['geometry'], indent=2))


if __name__ == '__main__':
    main()
