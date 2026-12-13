"""Rebuild the photo-confirmed Spieker Plaza portico in a single native place."""
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh

from merge_checked_native import (
    apply_layout, field, folder_body, group_bytes, index_layout,
    layout, open_mapping, packed_group, scoped_ids, serialized, write_with_edits,
)
from probe import BASE, DIST, HOST, blob, columns
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners, pack_node

HERE = Path(__file__).resolve().parent
CANDIDATE = HERE / 'Haas Pavilion - Spieker Plaza.rbxlx'
WALL = HOST + '-wall-finish'
ENTRANCE = HOST + '-spieker-plaza-entrance'
FEATURE = 'w24025440'
WALL_IDS = {FEATURE + '-0-14', FEATURE + '-0-15'}
ORIGIN = np.array([-324.72698, 240.79050])
END = np.array([-320.12536, 268.57230])
AXIS = (END - ORIGIN) / np.linalg.norm(END - ORIGIN)
OUTWARD = np.array([AXIS[1], -AXIS[0]])
LEFT, RIGHT = .10, 28.05
BOTTOM, TOP = 18.80, 36.90
GRADE, FACE, BACK = 18.94, .13, -5.40
SCALE = .28


def coordinates(points):
    horizontal = points[..., [0, 2]] - ORIGIN
    return np.stack((horizontal @ AXIS, points[..., 1], horizontal @ OUTWARD), axis=-1)


def split(poly, values):
    """Split packed position/normal/UV corners, retaining interpolated attributes."""
    inside, outside = [], []
    for i, current in enumerate(poly):
        before, after = values[i - 1], values[i]
        if (before >= 0) != (after >= 0):
            vertex = poly[i - 1] + (current - poly[i - 1]) * (before / (before - after))
            inside.append(vertex)
            outside.append(vertex)
        (inside if after >= 0 else outside).append(current)
    return np.array(inside), np.array(outside)


def cut_wall(row, original):
    pos = original[0]
    corner = np.concatenate(original, axis=2).astype(float)
    local = coordinates((pos + row['center']) * SCALE)
    lo, hi = local.min(axis=1), local.max(axis=1)
    affected = ((hi[:, 0] > LEFT) & (lo[:, 0] < RIGHT)
                & (hi[:, 1] > BOTTOM) & (lo[:, 1] < TOP)
                & (lo[:, 2] > -.55) & (hi[:, 2] < .20))
    assert affected.sum() > 100
    retained = [corner[~affected]]
    fragments = []
    for candidate in corner[affected]:
        poly = candidate
        for axis, threshold, direction in (
            (0, LEFT, 1), (0, RIGHT, -1), (1, BOTTOM, 1), (1, TOP, -1),
        ):
            if len(poly) < 3:
                break
            local_poly = coordinates((poly[:, :3] + row['center']) * SCALE)
            poly, outside = split(poly, (local_poly[:, axis] - threshold) * direction)
            for i in range(1, len(outside) - 1):
                tri = outside[[0, i, i + 1]]
                if np.linalg.norm(np.cross(tri[1, :3] - tri[0, :3],
                                           tri[2, :3] - tri[0, :3])) > 1e-7:
                    fragments.append(tri)
    retained.append(np.asarray(fragments))
    kept = np.concatenate(retained)
    packed, counts = pack_corners([(kept[..., :3], '<f4'),
                                   (kept[..., 3:6], '<f4'),
                                   (kept[..., 6:], '<f4')])
    return packed, {**row, 'faces': len(kept), 'counts': counts}, int(affected.sum())


def build_entrance():
    stone = (173, 160, 133, 255)
    pier = (190, 178, 150, 255)
    soffit = (140, 129, 107, 255)
    glass = (42, 55, 56, 255)
    clerestory = (66, 80, 81, 255)
    dark = (37, 39, 36, 255)
    bronze = (106, 85, 56, 255)
    pieces = []

    def box(x0, x1, y0, y1, z0, z1, color):
        low, high = np.array([x0, y0, z0]), np.array([x1, y1, z1])
        assert np.all(high > low)
        mesh = trimesh.creation.box(extents=high - low)
        mesh.apply_translation((high + low) / 2)
        mesh.visual.vertex_colors = np.broadcast_to(color, (len(mesh.vertices), 4)).copy()
        pieces.append(mesh)

    # Full-depth portal posts, jambs, ceiling and bottom closure.
    for lo, hi in ((LEFT-.04, .82), (8.58, 10.48), (17.81, 19.70), (27.34, RIGHT+.04)):
        box(lo, hi, BOTTOM-.04, TOP+.03, BACK-.10, FACE, pier)
    box(LEFT, RIGHT, TOP-.27, TOP+.025, BACK-.10, FACE, soffit)
    box(LEFT, RIGHT, BOTTOM-.05, GRADE, BACK-.10, FACE, stone)

    # Gridded high glazing over the stone entrance screen.
    box(.82, 27.34, 29.18, 32.10, BACK-.07, BACK, clerestory)
    box(.82, 27.34, 32.10, TOP-.27, BACK-.07, BACK, soffit)
    for lo, hi in ((.82, 8.58), (10.48, 17.81), (19.70, 27.34)):
        for x in np.linspace(lo+.08, hi-.08, 14):
            box(x-.034, x+.034, 29.18, 32.10, BACK, BACK+.075, dark)
    # The clerestory sits above the historic screen as a short, gridded band.
    for y in np.arange(29.20, 32.08, .59):
        box(.82, 27.34, y, y+.065, BACK, BACK+.075, dark)

    box(.82, 27.34, GRADE, 29.85, BACK-.14, BACK-.055, stone)
    # Earlier facade silhouette, with raised end panels and a central stepped lintel.
    box(.82, 4.42, GRADE, 30.66, BACK-.055, BACK+.55, stone)
    box(23.74, 27.34, GRADE, 30.66, BACK-.055, BACK+.55, stone)
    box(11.15, 16.95, 29.78, 30.32, BACK-.055, BACK+.24, stone)
    for lo, hi in ((4.42, 7.32), (11.48, 13.90), (14.41, 16.81), (20.76, 23.74)):
        box(lo, hi, GRADE, 25.98, BACK-.055, BACK+.14, glass)
        box(lo, hi, 21.52, 22.29, BACK+.14, BACK+.192, clerestory)
        for x in (lo, (lo+hi)/2, hi-.087):
            box(x, x+.087, GRADE, 21.52, BACK+.14, BACK+.24, bronze)
        for y in (GRADE, 20.15, 21.45):
            box(lo, hi, y, y+.065, BACK+.14, BACK+.24, bronze)
        for x in (lo-.20, hi):
            box(x, x+.20, GRADE, 29.78, BACK-.055, BACK+.32, pier)
        box(lo, hi, 25.98, 29.85, BACK-.055, BACK+.22, stone)
    for lo, hi in ((1.10, 3.89), (24.04, 27.05)):
        for x in np.arange(lo, hi, .19):
            box(x, x+.055, GRADE, 26.80, BACK+.55, BACK+.625, pier)
    mesh = trimesh.util.concatenate(pieces)
    transform = np.array([[AXIS[0], 0, OUTWARD[0], ORIGIN[0]], [0, 1, 0, 0],
                          [AXIS[1], 0, OUTWARD[1], ORIGIN[1]], [0, 0, 0, 1]])
    mesh.apply_transform(transform)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert np.all(mesh.area_faces > 0)
    return mesh


def xml_group(container):
    return ET.tostring(container[0], encoding='utf-8')


def digest(path):
    with path.open('rb') as stream:
        return sha256_file(stream)


def sha256_file(stream):
    h = sha256()
    while block := stream.read(4 << 20):
        h.update(block)
    return h.hexdigest()


def check_untouched(base, result, edits):
    before = after = 0
    for lo, hi, data in sorted(edits, key=lambda item: item[:2]) + [(len(base), len(base), b'')]:
        for start in range(before, lo, 4 << 20):
            length = min(4 << 20, lo - start)
            assert base[start:start+length] == result[after:after+length]
            after += length
        assert result[after:after+len(data)] == data
        before, after = hi, after + len(data)
    assert after == len(result)


def main():
    mesh = build_entrance()
    with open_mapping(BASE) as base:
        start, end, meta = field(base, 'manifest')
        assert meta['metersPerStud'] == SCALE
        original_meta = {r['node']: r for r in meta['meshes'] if r['node'] in
                         (WALL, 'Collision-' + HOST)}
        wall = original_meta[WALL]
        collider = original_meta['Collision-' + HOST]
        native_corners = columns(base, collider)[0].reshape(-1, 3)
        footprint = ((native_corners + collider['center']) * SCALE)[:, [0, 2]]
        assert max(np.min(np.linalg.norm(footprint-p, axis=1)) for p in (ORIGIN, END)) < .00003
        packed, updated, clipped = cut_wall(wall, columns(base, wall))
        wall_container = ET.Element('Geometry')
        put_bytes(wall_container, wall['key'], packed)
        meta['meshes'][meta['meshes'].index(wall)] = updated
        arrays = ET.Element('Geometry')
        extents = pack_node(np.eye(4), mesh, {'vertex_colors': mesh.visual.vertex_colors},
                            np.zeros(3), SCALE, arrays, ET.Element('Images'), meta, ENTRANCE, None)
        addition = meta['meshes'][-1]
        addition['walkable'] = False
        assert len(extents) == 1 and sum(r['key'] == addition['key'] for r in meta['meshes']) == 1
        meta['triangles'] = sum(r['faces'] for r in meta['meshes'])
        prior = index_layout(layout(base))
        retired = {key: (entry, None) for key, entry in prior.items()
                   if entry[1].get('wall') in WALL_IDS and entry[1]['xyz'][1] < 37}
        assert len(retired) == 35 and all(e[0][1]['feature'] == FEATURE for e in retired.values())
        wall_span = packed_group(base, 'Geometry', wall['key'])
        geom = folder_body(base, 'Geometry')
        edits = [(start, end, serialized(meta)), (*wall_span, xml_group(wall_container)),
                 (geom, geom, xml_group(arrays)), *apply_layout(base, retired)]
        assert not CANDIDATE.exists()
        try:
            write_with_edits(base, CANDIDATE, edits)
            with open_mapping(CANDIDATE) as result:
                check_untouched(base, result, edits)
                assert field(result, 'manifest')[2] == meta
                assert scoped_ids(prior, result, r'^((facade|trim)-w24025440-0-(14|15)-)') == retired
                assert blob(result, updated) == packed
                kept_wall = (columns(result, updated)[0] + updated['center']) * SCALE
                local_centers = coordinates(kept_wall.mean(axis=1))
                aperture = ((local_centers[:, 0] > LEFT + .02)
                            & (local_centers[:, 0] < RIGHT - .02)
                            & (local_centers[:, 1] > BOTTOM + .02)
                            & (local_centers[:, 1] < TOP - .02)
                            & (abs(local_centers[:, 2]) < .16))
                assert not np.any(aperture), local_centers[aperture]
                xyz = (columns(result, addition)[0] + addition['center']) * SCALE
                error = np.max(np.abs(xyz - mesh.triangles))
                assert error < .00003
        except BaseException:
            CANDIDATE.unlink(missing_ok=True)
            raise
        collider_hash = sha256(group_bytes(base, 'Geometry', collider['key'])).hexdigest()
    sources = [
        {'url': 'https://dac.berkeley.edu/wayfinding/campus-buildings/haas-pavilion',
         'cached_photos': [
             str(DIST/'accessibility-photos/af920a7d5f9d212424.jpg'),
             str(DIST/'accessibility-photos/23d5de42cbc9ba168c.jpg')],
         'observation': 'Three tall rectangular portals, two plain piers, a deep soffit, gridded high glazing, an inset older screen and dark door glazing.'},
        {'url': 'https://newsarchive.berkeley.edu/news/berkeleyan/1999/0331/haas.html',
         'observation': 'Spieker Plaza fronts the preserved historic east entrance.'},
        {'source': '.cache/osm/a34cccfeb0fa9cfd8466a8b1.json',
         'way_ids': [24025440, 234529340, 1367998732, 1367998733, 1367998729],
         'observation': 'The mapped approach crosses the east footprint near the midpoint of the two rebuilt runs. The mapped steps continue about 5.6 m inland. This supports the scale of the visual recess, with the doors inferred near the inland end.'},
    ]
    receipt = {
        'status': 'native_mesh_verified', 'feature_id': FEATURE,
        'baseline': str(BASE), 'base_sha256': digest(BASE),
        'candidate': str(CANDIDATE), 'candidate_sha256': digest(CANDIDATE),
        'mesh_scope_regex': r'^'+HOST+r'-(wall-finish|spieker-plaza-entrance)$',
        'placement_scope_regex': r'^(facade|trim)-w24025440-0-(14|15)-',
        'affected_nodes': [{'node': WALL, 'key': wall['key'], 'faces_before': wall['faces'],
                            'faces_after': updated['faces'], 'source_faces_clipped': clipped},
                           {'node': ENTRANCE, 'key': addition['key'], 'faces_after': addition['faces']}],
        'retired_procedural_child_ids': sorted(retired),
        'sources': sources,
        'geometry': {'wall_ends_assembled_east_south_m': [ORIGIN.tolist(), END.tolist()],
                     'portico_width_m': RIGHT-LEFT, 'recess_depth_m': FACE-BACK,
                     'recess_depth_basis': 'Mapped step run provides a depth proxy. No door-plane survey.',
                     'threshold_assembled_y_m': GRADE, 'soffit_top_assembled_y_m': TOP,
                     'portal_count': 3},
        'physical_contact': {'ground_native_sample_range_m': [18.896, 18.933],
                             'threshold_above_sampled_grade_m': [.007, .044],
                             'closure_bottom_assembled_y_m': BOTTOM-.05,
                             'host_footprint_endpoint_tolerance_m': .00003,
                             'host_collision_packed_group_sha256': collider_hash,
                             'walkable': False},
        'verification': {'unchanged_xml_ranges_byte_identical': True,
                         'scoped_manifest_and_recipe_readback': True,
                         'watertight_individual_portico_solids': True,
                         'entrance_decoded_max_corner_error_m': float(error)},
        'limitations': ['Depth is a map-based estimate. Width and height of individual pieces are photo proportions.',
                        'Original exterior collision is retained at the existing footprint. The recess and opaque glazing are visual and cannot be entered.',
                        'Exact threshold survey, relief artwork, lettering, approach stairs and ramp were held. Studio and runtime appearance were not tested.'],
    }
    (HERE/'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ('status','candidate_sha256','affected_nodes','verification')},indent=2))


if __name__ == '__main__':
    main()
