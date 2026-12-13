"""Read the frozen Hillside geometry, mapped wall controls, and source coverage."""
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import field, group_bytes, index_layout, layout, open_mapping
from native_doe_north_portico import _native_blob

OUT = Path(__file__).resolve().parent
CAMPUS = OUT.parents[1]
ROOT = CAMPUS.parents[1]
V20 = CAMPUS / 'ground-photo-campus-v20-verified'
BASE = V20 / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
PATCH = OUT / 'Foothill Hillside 6-8 - V20 Hold.rbxlx'
FROZEN = '45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94'
FEATURE = 'w473599691'
NEIGHBORS = ['w24907719', 'w35894521', 'w473599692', 'w473599694']


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def inspect():
    assert digest(BASE) == FROZEN
    manifest = json.loads((V20 / 'Rebuilt/geometry/manifest.json').read_text())
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    scale = manifest['meters_per_stud']
    with open_mapping(BASE) as place:
        _, _, native = field(place, 'manifest')
        assert native['metersPerStud'] == scale
        records = []
        for row in native['meshes']:
            if FEATURE not in row['node']:
                continue
            packed = group_bytes(place, 'Geometry', row['key'])
            local = geometry_columns(row, _native_blob(ET.fromstring(packed)))[0]
            world = (local.astype(float) + row['center']) * scale + origin
            corners = world.reshape(-1, 3)
            normals = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
            records.append({
                'node': row['node'], 'key': row['key'], 'faces': len(world),
                'bounds_east_up_south_m': [corners.min(axis=0).tolist(), corners.max(axis=0).tolist()],
                'vertical_faces': int(np.count_nonzero(abs(normals[:, 1]) < 1e-5)),
            })
        placements = sorted(key for key in index_layout(layout(place)) if FEATURE in key)
        neighbors = sorted({row['node'] for row in native['meshes']
                            if any(way in row['node'] for way in NEIGHBORS)})
    geo = ROOT / 'build/roofer-campus-full-density' / FEATURE / 'footprint.geojson'
    outline = np.array(json.loads(geo.read_text())['features'][0]['geometry']['coordinates'][0])
    edges = np.diff(outline, axis=0)
    runs = [{'edge_index': int(i), 'start_utm': outline[i].tolist(),
             'end_utm': outline[i+1].tolist(), 'length_m': float(np.linalg.norm(edges[i]))}
            for i in np.flatnonzero(np.linalg.norm(edges, axis=1) >= 10)]
    lidar = []
    for flight in ['primary', 'reference']:
        path = ROOT / '.cache/return-roofs-campus' / f'{FEATURE}-{flight}.npy'
        points = np.load(path, allow_pickle=False)
        lidar.append({'file': str(path), 'sha256': digest(path), 'shape': points.shape,
                      'column_min': points.min(axis=0).tolist(), 'column_max': points.max(axis=0).tolist()})
    result = {
        'feature': next(row for row in manifest['features'] if row['id'] == FEATURE),
        'origin_east_up_south_m': origin.tolist(), 'meters_per_stud': scale,
        'bounds_wsen': manifest['bounds_wsen'], 'nodes': records, 'placement_ids': placements,
        'neighbor_nodes': neighbors, 'outline_source': str(geo), 'outline_sha256': digest(geo),
        'outline_long_runs_epsg_32610': runs, 'roof_control_arrays': lidar,
    }
    assert records and neighbors
    (OUT / 'geometry-readback.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    inspect()
    shutil.copyfile(BASE, PATCH)
    assert digest(BASE) == digest(PATCH) == FROZEN
    print(f'Byte-identical hold verified: {FROZEN}')
