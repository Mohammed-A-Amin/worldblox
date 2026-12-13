from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from benchmark_native import geometry_columns
from merge_checked_native import field, group_bytes, open_mapping, layout, index_layout
from native_doe_north_portico import _native_blob
from worldblox.grid import Grid
from worldblox.terrain import TerrainFaces

OUT = Path(__file__).resolve().parent
RELEASE = OUT.parents[1] / 'ground-photo-campus-v20-verified'
BASE = RELEASE / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
GEOMETRY = RELEASE / 'Rebuilt/geometry'
FEATURE = 'w28134905'
EXPECTED = '45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def mesh_xyz(source, row, scale, origin):
    blob = _native_blob(ET.fromstring(group_bytes(source, 'Geometry', row['key'])))
    # Mapped meshes omit vertex color, so read their position indices directly.
    if len(row['counts']) == 3:
        p, n, uv = row['counts']
        vertices = np.frombuffer(blob, dtype='<f4', count=p*3).reshape(-1, 3)
        indices = np.frombuffer(blob, dtype='<u2', offset=(3*p+3*n+2*uv)*4)
        xyz = vertices[indices.reshape(row['faces'], 3, 3)[:, :, 0]]
    else:
        xyz = geometry_columns(row, blob)[0]
    return (xyz + row['center']) * scale + origin


def main():
    assert digest(BASE) == EXPECTED
    frame = json.loads((GEOMETRY / 'manifest.json').read_text())
    origin = np.array(frame['assembled_origin_east_up_south_m'])
    grid = Grid(frame['bounds_wsen'], frame['tile_size_m'])
    snapshot = Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
    elements = json.loads(snapshot.read_text())['elements']
    way = next(r for r in elements if r['type'] == 'way' and r['id'] == 28134905)
    by_id = {r['id']: r for r in elements if r['type'] == 'node'}
    xy = np.array([grid.project(by_id[i]['lon'], by_id[i]['lat']) for i in way['nodes']])
    # Projected coordinates and elevations follow the exact frozen V20 frame.
    axis = (xy[1] - xy[2]) / np.linalg.norm(xy[1] - xy[2])
    outward = np.array([-axis[1], axis[0]])
    t = np.array([.05, .25, .5, .75, .95])
    east_points = xy[2] + t[:, None] * (xy[1] - xy[2])
    sample_points = east_points + outward * .75
    tile = next(r for r in frame['tiles'] if r['id'] == 'r03_c02')
    terrain = TerrainFaces(np.array(tile['bounds_east_south_m']),
                           np.load(GEOMETRY / 'terrain/r03_c02.npy'))
    grades = terrain.height(sample_points)
    rows = []
    with open_mapping(BASE) as source:
        program = field(source, 'manifest')[2]
        scale = program['metersPerStud']
        assert scale == frame['meters_per_stud']
        for row in program['meshes']:
            if FEATURE not in row['node']:
                continue
            xyz = mesh_xyz(source, row, scale, origin)
            assert len(xyz) == row['faces'] and np.isfinite(xyz).all()
            flat = xyz.reshape(-1, 3)
            plan = xyz[:, :, [0, 2]] - xy[2]
            along = plan @ axis
            normal = plan @ outward
            east = (abs(normal) < .005).all(axis=1) & (along.min(axis=1) > -.01) & (along.max(axis=1) < np.linalg.norm(xy[1] - xy[2]) + .01)
            east_xyz = xyz[east]
            rows.append({'node': row['node'], 'key': row['key'], 'faces': len(xyz),
                         'walkable': row['walkable'], 'bounds_m': [flat.min(axis=0).tolist(), flat.max(axis=0).tolist()],
                         'east_plane_faces': int(east.sum()),
                         'east_plane_vertex_elevations_m': np.unique(east_xyz[:, :, 1].round(4)).tolist()})
        placements = [row for k, (_, row) in index_layout(layout(source)).items() if FEATURE in k]
    data = {'baseline_sha256': EXPECTED, 'origin_m': origin.tolist(), 'meters_per_stud': scale,
            'bounds_wsen': frame['bounds_wsen'], 'osm_snapshot': str(snapshot), 'osm_way_version': way['version'],
            'osm_outline_east_south_m': xy.tolist(), 'osm_vertex_ids': way['nodes'],
            'osm_edge_lengths_m': np.linalg.norm(np.diff(xy, axis=0), axis=1).tolist(),
            'east_edge_axis_south_to_north': axis.tolist(), 'east_outward': outward.tolist(),
            'east_grade_samples': [{'edge_fraction': float(frac), 'east_south_m': point.tolist(),
                                    'elevation_m': float(grade) if np.isfinite(grade) else None}
                                   for frac, point, grade in zip(t, sample_points, grades)],
            'packed_nodes': rows, 'packed_placement_count': len(placements),
            'placement_count_by_wall': dict(sorted(Counter(row['wall'] for row in placements).items())),
            'sample_plant_placement_ids': [row['id'] for row in placements[:8]]}
    (OUT / 'native-readback.json').write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    main()
