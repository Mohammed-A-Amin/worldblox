"""Replay the photo-fitted Philosophy Hall north entrance and central bay."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

FEATURE = 'w24025422'
HOST = 'r03_c05_w24025422_0_0_0_building'
ORIGIN = np.array([783.0683062573597, 57., 405.1282866519269])
ANCHOR = np.array([786.676, 479.228])
AXIS = np.array([.957, -.289])
AXIS /= np.linalg.norm(AXIS)
OUTWARD = AXIS[::-1] * [1, -1]
STOCK = {f'facade-{FEATURE}-0-21-0-{i}' for i in (1, 2, 3)}
SCALE = .28
STONE = (161, 153, 136, 255)
TRIM = (191, 182, 158, 255)
SHADOW = (41, 40, 37, 255)
GLASS = (52, 61, 65, 255)
FRAME = (87, 80, 64, 255)
GRADE = 92.14


def named(parent):
    return {item.findtext('Properties/string[@name="Name"]'): item for item in parent.findall('Item')}


def value(item):
    return item.find('Properties/string[@name="Value"]')


def payload(tree):
    return named(named(named(tree.getroot())['ReplicatedStorage'])['WorldbloxPreview'])


def blob(folder):
    return base64.b64decode(''.join(value(part).text for _, part in sorted(named(folder).items())),
                            validate=True)


def projected_triangles(row, data):
    count = row['counts'][0]
    vertices = np.frombuffer(data, '<f4', count=count * 3).reshape(-1, 3)
    corners = np.frombuffer(data, '<u2', count=row['faces'] * 3 * len(row['counts']),
                            offset=len(data) - row['faces'] * 6 * len(row['counts']))
    world = (vertices[corners.reshape(row['faces'], 3, -1)[:, :, 0]] + row['center']) * SCALE + ORIGIN
    xz = world[:, :, [0, 2]] - ANCHOR
    return np.stack((xz @ AXIS, world[:, :, 1], xz @ OUTWARD), axis=-1)


class Relief:
    def __init__(self):
        self.pieces = []

    def solid(self, vertices, faces, color):
        local = np.asarray(vertices)
        xz = ANCHOR + local[:, :1] * AXIS + local[:, 2:] * OUTWARD
        world = np.column_stack((xz[:, 0], local[:, 1], xz[:, 1]))
        mesh = trimesh.Trimesh(world - ORIGIN, faces, process=True)
        mesh.fix_normals()
        if not mesh.is_volume:
            raise ValueError('Expected a closed, outward-facing facade solid')
        mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
        self.pieces.append(mesh)

    def polygon(self, profile, depths, color):
        # Convex profile extruded into a closed prism.
        n = len(profile)
        vertices = [(x, y, depth) for depth in depths for x, y in profile]
        faces = [(0, i, i+1) for i in range(1, n-1)]
        faces += [(n, n+i+1, n+i) for i in range(1, n-1)]
        for i in range(n):
            j = (i+1) % n
            faces.extend(((i, n+i, j), (j, n+i, n+j)))
        self.solid(vertices, faces, color)

    def box(self, x1, x2, y1, y2, d1, d2, color):
        self.polygon([(x1,y1), (x2,y1), (x2,y2), (x1,y2)], (d1,d2), color)

    def arch(self, x, radius, floor, spring, rise):
        angle = np.linspace(0, np.pi, 13)
        return [(x+radius, floor), *zip(x+radius*np.cos(angle), spring+rise*np.sin(angle)),
                (x-radius, floor)]

    def arch_ring(self, inner, outer, depths, color):
        for i in range(len(inner)-1):
            self.polygon([inner[i], outer[i], outer[i+1], inner[i+1]], depths, color)


def make_reliefs():
    center = .18
    door = Relief()
    door.box(-.51, .94, 94.20, 96.24, -.07, .063, STONE)
    opening = door.arch(center, 1.02, 92.62, 94.65, .64)
    surround = door.arch(center, 1.23, 92.62, 94.65, .82)
    bead = door.arch(center, 1.11, 92.62, 94.65, .72)
    door.polygon(opening, (-.07, .085), SHADOW)
    door.arch_ring(opening, bead, (-.055, .22), FRAME)
    door.arch_ring(bead, surround, (-.055, .28), TRIM)
    door.box(-1.11, 1.47, GRADE-.035, 92.62, -.06, .33, STONE)
    for x in (-.32, .20, .72):
        door.box(x-.021, x+.021, 92.65, 94.56, .085, .104, FRAME)
    door.box(-.34, .74, 94.28, 94.34, .085, .104, FRAME)
    door.box(-.34, .74, 94.53, 94.58, .085, .104, FRAME)
    door.box(center-.28, center+.28, 95.70, 96.15, -.045, .115, TRIM)

    bay = Relief()
    # The upper infill seals the two remaining stock window cutouts in this wall.
    bay.box(-.51, .94, 96.24, 103.23, -.07, .063, STONE)
    bay.box(-1.10, 1.46, 96.40, 100.88, -.07, .105, STONE)
    bay.box(-1.15, 1.51, 96.40, 96.53, .06, .26, TRIM)
    bay.box(-1.15, 1.51, 100.74, 100.88, .05, .22, TRIM)
    for x in (-.65, .18, 1.01):
        for bottom, spring, rise, color in ((96.57, 99.52, .10, GLASS),
                                             (99.69, 100.26, .31, STONE)):
            inner = bay.arch(x, .32, bottom, spring, rise)
            outer = bay.arch(x, .39, bottom, spring, rise+.08)
            bay.polygon(inner, (.105, .125), color)
            bay.arch_ring(inner, outer, (.105, .19), TRIM)
        bay.box(x-.32, x+.32, 98.12, 98.20, .125, .16, FRAME)
        bay.box(x-.024, x+.024, 96.57, 99.52, .125, .16, FRAME)
    return {'North-Arch': door, 'North-Triple-Bay': bay}


def replay_philosophy_hall(place, geometry_manifest):
    """Modify a caller-owned local copy and return the integration receipt."""
    place = Path(place)
    if (geometry_manifest['meters_per_stud'] != SCALE or
            not np.allclose(geometry_manifest['assembled_origin_east_up_south_m'], ORIGIN,
                            rtol=0, atol=1e-7)):
        raise ValueError('Unexpected Berkeley assembly frame')
    tree = ET.parse(place)
    package = payload(tree)
    manifest_value = value(package['manifest'])
    metadata = json.loads(manifest_value.text)
    sidecar = place.with_name('conversion.json')
    if json.loads(sidecar.read_text()) != {'place': place.name, **metadata}:
        raise ValueError('Place and conversion sidecar disagree')
    arrays = named(package['Geometry'])
    mesh_rows = {row['node']: row for row in metadata['meshes']}
    wall = mesh_rows[HOST+'-wall-finish']
    collision = mesh_rows['Collision-'+HOST]
    native_wall = projected_triangles(wall, blob(arrays[wall['key']]))
    # Probe the retained surface around the patch. The two OSM wall planes meet here.
    joined = native_wall[(abs(native_wall[:, :, 2]).max(1) < .06) &
                         (abs(native_wall[:, :, 0]).max(1) < 2.2)]
    if len(joined) < 25 or joined[:, :, 0].min() > -1.65 or joined[:, :, 0].max() < 2:
        raise ValueError('Native north wall does not match the surveyed patch')
    removed = set()
    for entry in [package['LocalFacadePlacements'], *named(package['FacadeBatches']).values()]:
        ref = value(entry)
        recipe = json.loads(ref.text)
        rows = recipe['modules'] if isinstance(recipe, dict) else recipe
        dropped = [row for row in rows if row['id'] in STOCK]
        for row in dropped:
            if row['id'] in removed or row['feature'] != FEATURE or row['kit'] != 'Inset-TallSash':
                raise ValueError('Unexpected Philosophy Hall replacement target')
            removed.add(row['id'])
        if dropped:
            rows[:] = [row for row in rows if row['id'] not in STOCK]
            ref.text = json.dumps(recipe, separators=(',', ':'))
    if removed != STOCK:
        raise ValueError('Expected all three original central window modules')

    additions = {}
    for suffix, relief in make_reliefs().items():
        node = f'{FEATURE}-{suffix}'
        _, _, geometry, images, packed = preview_document(node, SCALE)
        solid = trimesh.util.concatenate(relief.pieces)
        pack_node(np.eye(4), solid, {'vertex_colors': solid.visual.vertex_colors},
                  np.zeros(3), SCALE, geometry, images, packed, node, None)
        row, = packed['meshes']
        data = blob(named(geometry)[row['key']])
        row.update(key=node+'_1', walkable=False)
        if node in mesh_rows or row['key'] in arrays or row['maps']:
            raise ValueError('Duplicate native Philosophy Hall mesh or unexpected texture')
        triangles = projected_triangles(row, data)
        if not np.all(np.isfinite(triangles)) or triangles[:, :, 2].min() >= -.045:
            raise ValueError('Facade mesh has invalid coordinates or misses the wall')
        put_bytes(package['Geometry'], row['key'], data)
        metadata['meshes'].append(row)
        additions[node] = {'triangles': row['faces'], 'sha256': hashlib.sha256(data).hexdigest(),
                           'local_bounds_m': [triangles.reshape(-1, 3).min(0).tolist(),
                                              triangles.reshape(-1, 3).max(0).tolist()]}
    metadata['triangles'] += sum(record['triangles'] for record in additions.values())
    manifest_value.text = json.dumps(metadata, separators=(',', ':'))
    with tempfile.TemporaryDirectory(dir=place.parent) as staged:
        staged = Path(staged)
        tree.write(staged/place.name, encoding='utf-8', xml_declaration=True)
        (staged/sidecar.name).write_text(json.dumps({'place': place.name, **metadata}, indent=2)+'\n')
        verify(staged/place.name, additions, {row['key']: hashlib.sha256(blob(arrays[row['key']])).hexdigest()
                for row in (wall, collision)})
        (staged/sidecar.name).replace(sidecar)
        (staged/place.name).replace(place)
    return {'feature': FEATURE, 'north_osm_access_node': 12632083052, 'tile': 'r03_c05',
            'native_meshes': additions, 'removed_procedural_ids': sorted(removed),
            'preserved_collision_node': collision['node'], 'retained_wall_node': wall['node'],
            'local_frame': {'origin_east_south_m': ANCHOR.tolist(), 'along': AXIS.tolist(),
                            'outward': OUTWARD.tolist(), 'meters_per_stud': SCALE},
            'measurements_m': {'cached_ground_control_elevation': GRADE, 'arch_clear_width': 2.04,
                               'arch_crown_elevation': 95.29, 'modeled_arch_sill_elevation': 92.62, 'window_bay_width': 2.56,
                               'window_bay_elevations': [96.40, 100.88]},
            'sources': ['accessibility-photos/99af6e78ac23d9afbf.jpg',
                        'photo-reference/bdb59afcffe2c508.jpg',
                        'accessibility-source/philosophy-hall.html',
                        'research/transfer/entrance-relief/berkeley-fitted-sills.json',
                        '.cache/osm/a34cccfeb0fa9cfd8466a8b1.json'],
            'limitations': 'Dimensions and colors are photo estimates registered to survey control. '
                           'The portal is shallow exterior relief. Existing approach and collision stay in place.',
            'verification': 'Reparsed native place and matching sidecar, checked relief blob hashes, '
                            'stock placement removal, exact host wall/collision blobs and wall join.'}


def verify(place, additions, retained):
    package = payload(ET.parse(place))
    metadata = json.loads(value(package['manifest']).text)
    assert json.loads(place.with_name('conversion.json').read_text()) == {'place': place.name, **metadata}
    assert metadata['triangles'] == sum(row['faces'] for row in metadata['meshes'])
    # The sidecar records the staged filename, which is the final filename too.
    arrays = named(package['Geometry'])
    for node, info in additions.items():
        row, = (row for row in metadata['meshes'] if row['node'] == node)
        assert row['faces'] == info['triangles']
        assert not row['walkable']
        assert hashlib.sha256(blob(arrays[row['key']])).hexdigest() == info['sha256']
    for key, digest in retained.items():
        assert hashlib.sha256(blob(arrays[key])).hexdigest() == digest
    for entry in [package['LocalFacadePlacements'], *named(package['FacadeBatches']).values()]:
        assert not any(ident+'"' in value(entry).text for ident in STOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    source, = args.baseline.rglob('*.rbxlx')
    args.destination.mkdir()
    place = args.destination/source.name
    shutil.copyfile(source, place)
    shutil.copyfile(source.with_name('conversion.json'), place.with_name('conversion.json'))
    manifest = json.loads((args.baseline/'Rebuilt/geometry/manifest.json').read_text())
    receipt = replay_philosophy_hall(place, manifest)
    args.destination.parent.joinpath('receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
