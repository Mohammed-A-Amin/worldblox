import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from audit_native_routes import GROUND, PAVING, SURVEYED_PAVING, TILE_PREFIX
from benchmark_native import geometry_columns, once, read, virtual_blobs
from merge_checked_native import field, group_bytes, open_mapping
from worldblox.experiment import mesh_heights

AREA = Path(__file__).resolve().parent
V21 = AREA.parents[1] / 'ground-photo-campus-v21-verified'
BASE = once(V21)
EXPECTED = '4582ce7baf3a721121fbc78472f3e25ef8acdf4096ca098add4a25e75ae9016b'
WALLS = Path('build/wall-observability')
FEATURES = ('r6415953.1', 'r6415953.4', 'w431329069', 'w431329071')
EDGE_IDS = [f'r6415953-e{number:04}' for number in (5, 13, 15)]


def mesh(triangles):
    points = triangles.reshape(-1, 3)
    return trimesh.Trimesh(points, np.arange(len(points)).reshape(-1, 3), process=False)


def signed_hits(triangles, eyes, headings, start, normal):
    body = mesh(triangles)
    hits, _, _ = body.ray.intersects_location(eyes, headings, multiple_hits=False)
    if not len(hits):
        return {"near_wall_rays": 0, "depth_range_m": None}
    depth = (hits[:, [0, 2]] - start) @ normal
    near = (depth >= -1.0) & (depth <= 1.5)
    return {
        'near_wall_rays': int(near.sum()),
        'depth_range_m': np.round([depth[near].min(), depth[near].max()], 3).tolist() if near.any() else None,
    }


def footprint(survey, edge_id, station, walk):
    points = survey[edge_id]
    support = np.isfinite(walk)
    relative_height = points[:, 2] - np.interp(points[:, 0], station[support], walk[support])
    band = (relative_height >= .4) & (relative_height <= 3.0)
    nearby = band & (abs(points[:, 1]) <= 1.5)
    return {
        'ground_level_count_within_1_5m': int(nearby.sum()),
        'ground_level_class_counts': {str(int(k)): int((points[nearby, 3] == k).sum()) for k in np.unique(points[nearby, 3])},
        'count_outside_wall_0_25_to_1_5m': int((nearby & (points[:, 1] >= .25)).sum()),
    }


def main():
    with BASE.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    assert digest == EXPECTED
    manifest = read(V21 / 'Rebuilt/geometry/manifest.json')
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    scale = manifest['meters_per_stud']
    shape_by_name, proxy_by_name, ground = {}, {}, []
    with open_mapping(BASE) as native:
        embedded = field(native, 'manifest')[2]
        assert embedded['metersPerStud'] == scale
        for row in embedded['meshes']:
            node = row['node']
            host = any(f'_{name}_' in node for name in FEATURES)
            name = TILE_PREFIX.sub('', node.removeprefix('Collision-'))
            paving = any(tile in node for tile in ('r03_c07_', 'r04_c07_', 'r04_c08_', 'r03_c08_')) and row.get('walkable') and (
                GROUND.fullmatch(name) or PAVING.search('_' + name) or SURVEYED_PAVING.fullmatch(name))
            if not (host or paving):
                continue
            data = group_bytes(native, 'Geometry', row['key'])
            blob = virtual_blobs(ET.fromstring(b'<root>' + data + b'</root>'))[row['key']]
            xyz = (geometry_columns(row, blob)[0].astype(float) + row['center']) * scale + origin
            if host:
                dest = proxy_by_name if node.startswith('Collision-') else shape_by_name
                dest[node] = xyz
            if paving:
                ground.append(xyz)

    pavement = mesh(np.concatenate(ground))
    edges = read(WALLS / 'edges.json')['features']
    results = {}
    for edge_id in EDGE_IDS:
        edge = edges[edge_id]
        start, axis, normal = (np.asarray(edge[key]) for key in ('start','axis','outward'))
        station = np.linspace(2.0, edge['length_m'] - 2.0, 30)
        row = start + station[:, None] * axis
        walk = mesh_heights(pavement, row + 1.7 * normal)
        if not np.isfinite(walk).any():
            results[edge_id] = {'walk_samples': 0, 'ray_count': 0}
            continue
        eyes_xz = np.repeat(row + 5 * normal, 3, axis=0)
        heights = (walk[:, None] + np.array([.6, 1.5, 2.4])).ravel()
        valid = np.isfinite(heights)
        eyes = np.c_[eyes_xz[:, 0], heights, eyes_xz[:, 1]][valid]
        headings = np.tile([-normal[0], 0, -normal[1]], (len(eyes), 1))
        readback = {}
        for name, tris in {**shape_by_name, **proxy_by_name}.items():
            hits = signed_hits(tris, eyes, headings, start, normal)
            if hits['near_wall_rays']:
                readback[name] = hits
        survey = {}
        for dataset in ('primary_lidar', 'evaluation_only_lidar'):
            with np.load(WALLS / f'{dataset}.npz') as data:
                survey[dataset] = footprint(data, edge_id, station, walk)
        results[edge_id] = {
            'start_east_south_m': start.tolist(),
            'end_east_south_m': (start + edge['length_m'] * axis).tolist(),
            'length_m': round(edge['length_m'], 3),
            'walk_range_navd88_m_at_1_7m_offset': np.round([np.nanmin(walk), np.nanmax(walk)], 3).tolist(),
            'walk_samples': int(np.isfinite(walk).sum()),
            'ray_count': len(eyes),
            'native_hits': readback,
            'survey': survey,
        }
    result = {'baseline_sha256': digest, 'origin_east_up_south_m': origin.tolist(),
              'meters_per_stud': scale, 'frontage': results}
    (AREA / 'native-readback.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
