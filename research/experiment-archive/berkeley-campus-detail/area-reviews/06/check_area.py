"""Read the assigned native chunks and grade the Evans cutter offline."""
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely import LineString, Point, Polygon
import trimesh

ROOT = Path.cwd()
DETAIL = ROOT / 'build/berkeley-campus-detail'
OUT = Path(__file__).resolve().parent
NATIVE = ROOT / 'build/berkeley-native-p516/Rebuilt/geometry'
OSM = ROOT / '.cache/osm/a34cccfeb0fa9cfd8466a8b1.json'
sys.path.insert(0, str(ROOT / 'research/berkeley/accuracy-pilot'))
from benchmark_native import children_by_name, geometry_columns
from grade_native_crossings import PAVING
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def decode_item(item):
    return base64.b64decode(''.join(
        chunk.findtext('Properties/string[@name="Value"]')
        for _, chunk in sorted(children_by_name(item).items())
    ), validate=True)


def mesh_from_triangles(triangles):
    vertices, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    return trimesh.Trimesh(vertices=vertices, faces=faces.reshape(-1, 3), process=False)


def main():
    audit = read(DETAIL / 'baseline-audit.json')
    place = ROOT / audit['place']
    source_hash = sha(place)
    assert source_hash == audit['sha256']
    tiles = ['r01_c03', 'r01_c04', 'r01_c05']
    manifest = read(NATIVE / 'manifest.json')
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    grid = Grid(manifest['bounds_wsen'])
    elements = read(OSM)['elements']
    nodes = {e['id']: e for e in elements if e['type'] == 'node'}
    ways = {e['id']: e for e in elements if e['type'] == 'way'}

    def coordinates(way):
        return [grid.project(float(nodes[n]['lon']), float(nodes[n]['lat'])) for n in way['nodes']]

    def polygon(way_id):
        return Polygon(coordinates(ways[way_id])).buffer(0)

    adjacency = {}
    for part, parent in ((1099761195, 1321995812), (1321995812, 24024349),
                         (431328517, 24025434), (109190447, 24025435),
                         (109190447, 24025434)):
        a, b = polygon(part), polygon(parent)
        adjacency[f'w{part}/w{parent}'] = {
            'footprint_separation_m': a.distance(b),
            'shared_boundary_m': a.boundary.intersection(b.boundary).length,
            'area_overlap_m2': a.intersection(b).area,
            'shared_osm_nodes': sorted(set(ways[part]['nodes']) & set(ways[parent]['nodes'])),
        }

    context = {}
    for tile in grid.tiles():
        if tile.key not in tiles:
            continue
        features = Counter()
        for node in nodes.values():
            tags = node.get('tags', {})
            kinds = [key for key, match in (
                ('mapped_tree_nodes', tags.get('natural') == 'tree'),
                ('mapped_entrance_nodes', tags.get('entrance') not in (None, 'no')),
            ) if match]
            if kinds and tile.polygon.covers(Point(grid.project(float(node['lon']), float(node['lat'])))):
                features.update(kinds)
        for way in ways.values():
            tags = way.get('tags', {})
            kind = {'steps': 'mapped_stair_ways', 'footway': 'mapped_footways',
                    'path': 'mapped_paths', 'pedestrian': 'mapped_pedestrian_ways'}.get(tags.get('highway'))
            if kind and len(way['nodes']) >= 2 and all(n in nodes for n in way['nodes']):
                if tile.polygon.intersects(LineString(coordinates(way))):
                    features[kind] += 1
        context[tile.key] = {'map': dict(features), 'packed_faces': Counter(), 'packed_chunks': Counter()}

    sections = children_by_name(ET.parse(place).getroot())
    package = children_by_name(children_by_name(sections['ReplicatedStorage'])['WorldbloxPreview'])
    payload = json.loads(package['manifest'].findtext('Properties/string[@name="Value"]'))
    items = children_by_name(package['Geometry'])
    ground = []
    paving = []
    shells = []
    used_blobs = {}
    center = np.asarray([805., 198.])
    for entry in payload['meshes']:
        name = entry['node']
        tile = name.removeprefix('Collision-')[:7]
        if tile not in context:
            continue
        surface = name.endswith('_ground')
        paved = bool(PAVING.search(name))
        shell = 'r6411209_' in name and name.endswith('_building')
        category = ('terrain' if surface else 'paving' if paved else 'vegetation'
                    if any(word in name.lower() for word in ('tree', 'crown', 'canopy', 'foliage', 'trunk'))
                    else 'other')
        local = context[tile]
        local['packed_faces'][category] += entry['faces']
        local['packed_chunks'][category] += 1
        if category == 'other':
            local.setdefault('other_mesh_names', []).append(name)
        if tile != 'r01_c05' or not entry.get('walkable') or not (surface or paved or shell):
            continue
        key = entry['key']
        blob = decode_item(items[key])
        used_blobs[name] = hashlib.sha256(blob).hexdigest()
        positions = geometry_columns(entry, blob)[0]
        triangles = (positions + entry['center']) * payload['metersPerStud'] + origin
        if shell:
            shells.append(triangles)
            continue
        xz = triangles[:, :, [0, 2]]
        keep = ((xz.min(axis=1) <= center + 40) & (xz.max(axis=1) >= center - 40)).all(axis=1)
        (ground if surface else paving).append(triangles[keep])

    host = mesh_from_triangles(np.concatenate(shells))
    assert host.is_volume
    ground = mesh_from_triangles(np.concatenate(ground))
    paving = mesh_from_triangles(np.concatenate(paving))

    cutter_path = OUT / 'evans-cutter.npz'
    cutter = np.load(cutter_path)
    ceiling = float(cutter['vertices'][:, 1].max())
    patched = trimesh.boolean.difference(
        [host, trimesh.Trimesh(vertices=cutter['vertices'], faces=cutter['faces'], process=False)],
        engine='manifold',
    )
    assert patched.is_volume
    floor_faces = np.flatnonzero(
        (patched.triangles[:, :, 1].max(axis=1) < ceiling - .015) & (patched.face_normals[:, 1] > .1)
    )
    candidate_floor = patched.submesh([floor_faces], append=True, repair=False)

    ring = LineString(coordinates(ways[1365665765]))
    evans = next(e for e in elements if e['type'] == 'relation' and e['id'] == 6411209)
    outer = next(m['ref'] for m in evans['members'] if m['role'] == 'outer')
    inner = next(m['ref'] for m in evans['members'] if m['role'] == 'inner')
    footprint = polygon(outer).difference(polygon(inner))
    segments = [part for part in shapely.get_parts(ring.intersection(footprint.buffer(-.12)))
                if part.geom_type == 'LineString' and part.length > .1]

    def sample(line, interval, edge):
        stations = np.linspace(edge, line.length - edge, max(2, 1 + int(line.length / interval)))
        return stations, shapely.get_coordinates(shapely.line_interpolate_point(line, stations))

    def height_result(xz):
        terrain = mesh_heights(ground, xz)
        path = mesh_heights(paving, xz)
        old = np.fmax(terrain, path)
        new = np.fmax(old, mesh_heights(candidate_floor, xz))
        return terrain, path, old, new

    def blocked(mesh, xz, height, above):
        points = np.c_[xz[:, 0], height + above, xz[:, 1]]
        return mesh.contains(points)

    ring_checks = []
    probe_batches = []
    for segment_id, line in enumerate(segments):
        stations, xy = sample(line, .25, .05)
        terrain, path, old, new = height_result(xy)
        assert np.isfinite(old).all() and np.isfinite(new).all()
        checks = {'segment': segment_id, 'length_m': line.length, 'positions': len(xy),
                  'paving_hits': int(np.isfinite(path).sum()),
                  'terrain_hits': int(np.isfinite(terrain).sum())}
        for height in (1.10, 1.65):
            checks[f'blocked_at_{height:.2f}m'] = [
                int(blocked(host, xy, old, height).sum()),
                int(blocked(patched, xy, old, height).sum()),
                int(blocked(patched, xy, new, height).sum()),
            ]
        deltas = abs(np.diff(new))
        index = int(deltas.argmax())
        checks.update(max_adjacent_candidate_change_m=float(deltas[index]),
                      jumps_over_0_18m=int((deltas > .18).sum()),
                      largest_change_endpoints_x_y_z_m=np.c_[xy[index:index+2,0],
                          new[index:index+2], xy[index:index+2,1]].tolist())
        ring_checks.append(checks)
        probe_batches.extend(zip(np.full(len(xy), segment_id), stations, xy[:,0], xy[:,1], old, new))

    _, xs = sample(ring, .25, .05)
    upper_before = mesh_heights(host, xs)
    upper_after = mesh_heights(patched, xs)
    paired = np.isfinite(upper_before) & np.isfinite(upper_after)
    stair = LineString(coordinates(ways[1381840388]))
    _, stair_xy = sample(stair, .15, .05)
    stair_ground, stair_paving, stair_old, stair_new = height_result(stair_xy)
    report = {
        'baseline_place_sha256': source_hash, 'osm_cache_sha256': sha(OSM),
        'cutter': {'path': str(cutter_path.relative_to(ROOT)), 'sha256': sha(cutter_path),
                   'frame': 'Worldblox Grid absolute east, up, south metres',
                   'native_to_grid': {'operation': '(positions + chunk_center) * scale + origin',
                                      'scale_m_per_stud': payload['metersPerStud'], 'origin_m': origin.tolist()},
                   'host': 'r6411209', 'tile': 'r01_c05', 'maximum_cutter_elevation_m': ceiling},
        'decoded_blob_sha256': used_blobs,
        'tile_context': context, 'footprint_identity': adjacency,
        'ring_segments': ring_checks,
        'ring_blocked_order': ['P516 walking surface', 'candidate shell on P516 walking surface',
                               'candidate shell on candidate walking surface'],
        'ring_upper_envelope': {'positions': len(xs), 'paired': int(paired.sum()),
            'lost_hits': int((np.isfinite(upper_before) & ~np.isfinite(upper_after)).sum()),
            'max_paired_delta_m': float(abs(upper_after[paired] - upper_before[paired]).max())},
        'mapped_stair_w1381840388': {'length_m': stair.length, 'positions': len(stair_xy),
            'paving_hits': int(np.isfinite(stair_paving).sum()),
            'paving_buried_by_5cm': int((stair_paving < stair_ground - .05).sum()),
            'candidate_height_change_gt_5cm': int((stair_new > stair_old + .05).sum())},
        'candidate_shell': {'before_faces': len(host.faces), 'after_faces': len(patched.faces),
                            'is_volume': bool(patched.is_volume)},
    }
    np.savetxt(OUT / 'evans-ring-probes.csv', probe_batches, delimiter=',', fmt='%.8f',
               header='segment,station_m,east_m,south_m,baseline_walking_up_m,candidate_walking_up_m', comments='')
    (OUT / 'measurements.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
