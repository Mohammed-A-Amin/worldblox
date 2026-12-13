"""Build and read back the documented east entry on the frozen V20 place."""
from hashlib import file_digest
import json
import re
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import (
    additions, field, folder_body, group_bytes, index_layout, layout, open_mapping,
    serialized, write_with_edits,
)
from native_doe_north_portico import _native_blob, _verify_mesh
from probe import GEOMETRY, HOST, OUT, SOURCE, measure
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners
from worldblox.terrain import TerrainFaces

FROZEN = '45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94'
PATCH = OUT / 'Berkeley Campus - Creekside East Entry.rbxlx'
NODE = HOST + '-east-entry'
KEY = '199-creekside-east-entry'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def controls(mapping, meta):
    manifest, origin, scale, points, host = measure(mapping, meta)
    entry = points[14023371980]
    south, north = points[260551357], points[3205736337]
    axis = (north - south) / np.linalg.norm(north - south)
    outward = np.array([-axis[1], axis[0]])
    registration = [float(np.linalg.norm(host[..., (0, 2)] - point, axis=-1).min())
                    for point in (south, entry, north)]
    assert max(registration) < .001 and outward[0] > .99
    tile = next(tile for tile in manifest['tiles'] if tile['id'] == 'r03_c03')
    surface = TerrainFaces(tile['bounds_east_south_m'], np.load(GEOMETRY / 'terrain/r03_c03.npy'))
    offsets = np.array([.10, .25, .50, 1., 2.])
    grades = surface.height(entry + offsets[:, None] * outward)
    assert np.ptp(grades) < .05

    # Probe three heights and five columns against the source wall triangles.
    local = host - [entry[0], grades[0], entry[1]]
    lateral = local[..., (0, 2)] @ axis
    depth = local[..., (0, 2)] @ outward
    hits = []
    for x in (-2.3, -1.5, -.6, 0., .8):
        for y in (.3, 1.2, 2.0):
            distances = []
            for i in np.flatnonzero((depth.min(1) > -.02) & (depth.max(1) < .02)):
                plane = np.stack((lateral[i], local[i, :, 1], np.ones(3)))
                if abs(np.linalg.det(plane)) < 1e-8:
                    continue
                weights = np.linalg.solve(plane, [x, y, 1.])
                if weights.min() >= -1e-8:
                    distances.append(float(weights @ depth[i]))
            assert distances
            hits.append(max(distances))
    assert max(hits) < .006
    nearby_placements = []
    for name, (_, row) in index_layout(layout(mapping)).items():
        if row.get('feature') == 'w24025425':
            p = np.array(row['xyz']) * scale + origin
            delta = p[[0, 2]] - entry
            if -3.3 <= delta @ axis <= 1.9 and abs(delta @ outward) < 1.0:
                nearby_placements.append(name)
    assert not nearby_placements, nearby_placements
    return origin, scale, entry, axis, outward, grades, offsets, registration, hits


def facade():
    faces, colors, bounds, ranges = [], [], {}, {}

    def box(name, x0, x1, y0, y1, z0, z1, color):
        points = np.array([[x0,y0,z0], [x1,y0,z0], [x1,y1,z0], [x0,y1,z0],
                           [x0,y0,z1], [x1,y0,z1], [x1,y1,z1], [x0,y1,z1]])
        assert np.all(points.max(0) > points.min(0))
        start = len(faces)
        for a, b, c, d in [(0,3,2,1), (4,5,6,7), (0,1,5,4),
                           (1,2,6,5), (2,3,7,6), (3,0,4,7)]:
            faces.extend([points[[a,b,c]], points[[a,c,d]]])
            colors.extend([(*color, 255)] * 2)
        ranges[name] = [start, len(faces)]
        bounds[name] = [points.min(0).tolist(), points.max(0).tolist()]

    panel, joint = (190, 188, 172), (115, 112, 100)
    frame, glass = (85, 80, 72), (64, 78, 77)
    x0, x1 = -2.70, 1.20
    box('joint backing', x0, x1, -.026, 4.84, -.010, .020, joint)
    box('south jamb cladding', x0, -2.18, -.025, 4.84, .019, .083, panel)
    box('north jamb cladding', .57, x1, -.025, 4.84, .019, .083, panel)
    box('between the lower units', -1.11, -.55, -.025, 2.11, .019, .083, panel)
    box('head cladding', -2.18, .57, 4.58, 4.84, .019, .083, panel)
    for i, (a, b) in enumerate(zip([-2.18,-1.64,-1.11,-.56,.01],
                                  [-1.64,-1.11,-.56,.01,.57])):
        box(f'middle cladding panel {i+1}', a+.006, b-.006, 2.11, 3.39, .019, .083, panel)

    def glazed(name, lo, hi, bottom, top, divisions, door=False):
        box(name + ' glass', lo, hi, bottom, top, .021, .030, glass)
        stops = np.linspace(lo, hi, divisions + 1)
        for i, x in enumerate(stops):
            a, b = max(lo, x-.032), min(hi, x+.032)
            box(f'{name} stile {i+1}', a, b, bottom, top, .030, .067, frame)
        box(name + ' head', lo+.032, hi-.032, top-.045, top, .030, .067, frame)
        box(name + ' sill', lo+.032, hi-.032, bottom, bottom+.045, .030, .067, frame)
        if door:
            box(name + ' pull', lo+.14, lo+.177, .89, 1.24, .067, .110, frame)

    glazed('south display glazing', -2.18, -1.11, .0, 2.11, 2)
    glazed('north hinged entry', -.55, .57, .0, 2.11, 1, door=True)
    glazed('upper clerestory', -2.18, .57, 3.39, 4.58, 5)
    return np.array(faces), np.array(colors, dtype=np.uint8), bounds, ranges


def main():
    assert digest(SOURCE) == FROZEN
    with open_mapping(SOURCE) as baseline:
        start, end, meta = field(baseline, 'manifest')
        origin, scale, entry, axis, outward, grades, offsets, registration, hits = controls(baseline, meta)
        assert all(row['node'] != NODE and row['key'] != KEY for row in meta['meshes'])
        local, rgba, bounds, ranges = facade()
        horizontal = entry + local[..., :1] * axis + local[..., 2:] * outward
        absolute = np.stack((horizontal[..., 0], local[..., 1]+grades[0], horizontal[..., 1]), axis=-1)
        studs = (absolute-origin) / scale
        center = studs.mean(axis=(0, 1))
        normal = np.cross(studs[:, 1] - studs[:, 0], studs[:, 2] - studs[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        blob, counts = pack_corners([
            (studs-center, '<f4'), (np.repeat(normal[:, None], 3, axis=1), '<f4'),
            (np.zeros((*studs.shape[:2], 2)), '<f4'), (np.repeat(rgba[:, None], 3, axis=1), 'u1'),
        ])
        row = dict(node=NODE, tile=None, key=KEY, chunk=1, center=center.tolist(),
                   counts=counts, faces=len(studs), maps={}, doubleSided=False, walkable=False)
        _verify_mesh(row, blob, meta)
        pack = ET.Element('Geometry')
        put_bytes(pack, KEY, blob)
        position = folder_body(baseline, 'Geometry')
        payload = ET.tostring(pack[0])
        updated = {**meta, 'meshes': [*meta['meshes'], row], 'triangles': meta['triangles'] + len(studs)}
        write_with_edits(baseline, PATCH, [(start, end, serialized(updated)), (position, position, payload)])
        spec = dict(key=KEY, baseline=str(SOURCE), patch=str(PATCH), patch_sha256=digest(PATCH),
                    nodes='^' + re.escape(NODE) + '$')
        with open_mapping(PATCH) as reopened:
            new_start, new_end, read_meta = field(reopened, 'manifest')
            read_row = read_meta['meshes'][-1]
            read_blob = _native_blob(ET.fromstring(group_bytes(reopened, 'Geometry', KEY)))
            _verify_mesh(read_row, read_blob, read_meta)
            decoded = (geometry_columns(read_row, read_blob)[0] + read_row['center']) * scale + origin
            error = float(abs(decoded - absolute).max())
            assert read_blob == blob and read_meta == updated and error < 1e-6
            new_pos = folder_body(reopened, 'Geometry')
            old_cursor = new_cursor = 0
            for old_a, old_b, new_a, new_b in sorted([
                (start, end, new_start, new_end), (position, position, new_pos, new_pos+len(payload)),
            ]):
                assert reopened[new_cursor:new_a] == baseline[old_cursor:old_a]
                old_cursor, new_cursor = old_b, new_b
            assert reopened[new_cursor:] == baseline[old_cursor:]
            _, _, _, transfer = additions({**meta, 'meshes': list(meta['meshes'])},
                                          meta, read_meta, baseline, baseline, reopened, spec)
            assert [item['node'] for item in transfer] == [NODE]
    assert digest(SOURCE) == FROZEN
    (OUT / 'receipt.json').write_text(json.dumps({
        'status': 'native_mesh_verified', 'feature_id': 'w24025425', 'estimated': True,
        'base_sha256': FROZEN, 'merge_spec': spec, 'merge_transfer': transfer,
        'sources': {
            'east_front_full': 'https://arqa.com/wp-content/uploads/2026/04/ucbdwinelleannex_photobybrucedamonte_01_retouched.jpg',
            'east_front_crosscheck': 'https://getredwood.com/wp-content/uploads/2025/08/2025-HSC_UC-Berkeley-Creekside-Center.pdf',
            'ground_glazing_closeup': 'https://news.berkeley.edu/wp-content/uploads/2025/04/DSPdoor1500.jpg',
            'footprint': 'https://www.openstreetmap.org/way/24025425',
            'main_door': 'https://www.openstreetmap.org/node/14023371980',
            'world_frame': str(GEOMETRY / 'manifest.json'),
        },
        'before': {'blind_wall_probes': len(hits), 'wall_depths_m': hits, 'adjacent_procedural_placements': 0},
        'after': {'triangles': row['faces'], 'bounds_by_part_local_m': bounds,
                  'triangle_ranges_by_part': ranges, 'absolute_bounds_east_up_south_m':
                  [decoded.min(axis=(0,1)).tolist(), decoded.max(axis=(0,1)).tolist()],
                  'main_door_east_south_m': entry.tolist(), 'local_tangent_east_south': axis.tolist(),
                  'local_outward_east_south': outward.tolist(), 'height_datum_m': float(grades[0]),
                  'grade_sample_offsets_m': offsets.tolist(), 'grade_samples_m': grades.tolist(),
                  'map_to_native_wall_registration_errors_m': registration,
                  'max_packed_vertex_error_m': error},
        'observed_checks': ['15 ground-level wall probes hit the existing wall plane',
                            'Frozen V20 SHA-256 before and after export',
                            'Native blob validation and decoded geometry round trip',
                            'All original place bytes outside the manifest matched',
                            'Merge helper selected exactly one mesh'],
        'limitations': [
            'The northern operable leaf is tied to the single mapped hinged entrance. Unit widths, heights, cladding limits, and relief are estimates from two ground photos scaled using a 2.11 m door and the modeled grade.',
            'Exterior appearance only. Glazing is shaded opaque geometry and the existing door collision is retained. Lettering, hardware pedestal, and landscaping are outside this mesh.',
            'Studio runtime and in-engine visual checks were not run.',
        ],
    }, indent=2) + '\n')
    print(f'{row["faces"]} triangles, {error:.3g} m max packed error, SHA-256 {spec["patch_sha256"]}')


if __name__ == '__main__':
    main()
