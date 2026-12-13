"""Read frozen University House south wall, collision and modeled approach."""
from hashlib import file_digest
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from benchmark_native import geometry_columns
from merge_checked_native import field, group_bytes, open_mapping
from native_doe_north_portico import _native_blob
from worldblox.terrain import TerrainFaces

OUT = Path(__file__).resolve().parent
RELEASE = OUT.parents[1] / 'ground-photo-campus-v20-verified'
BASE = RELEASE / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
GEOMETRY = RELEASE / 'Rebuilt/geometry'
EXPECTED = '45cbe01bed4e86311a614f9bd2535a4ff904fde5503f22f711cd68f4798a8e94'
HOST = 'r00_c02_w24025039_0_0_0_building'


def inspect():
    with BASE.open('rb') as stream:
        baseline_digest = file_digest(stream, 'sha256').hexdigest()
    assert baseline_digest == EXPECTED
    manifest = json.loads((GEOMETRY / 'manifest.json').read_text())
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    scale = manifest['meters_per_stud']

    meshes = {}
    with open_mapping(BASE) as mapping:
        metadata = field(mapping, 'manifest')[2]
        assert metadata['metersPerStud'] == scale
        rows = [row for row in metadata['meshes'] if 'w24025039' in row['node']]
        assert {row['node'] for row in rows} == {
            HOST, HOST + '-wall-finish', HOST + '-roof-finish', 'Collision-' + HOST
        }
        for row in rows:
            group = group_bytes(mapping, 'Geometry', row['key'])
            corners = geometry_columns(row, _native_blob(ET.fromstring(group)))[0]
            meshes[row['node']] = (corners + row['center']) * scale + origin

    collision = meshes['Collision-' + HOST]
    planar_points = np.unique(collision[:, :, [0, 2]].reshape(-1, 2), axis=0)
    candidates = planar_points[planar_points[:, 1] > 110]
    assert len(candidates) == 2
    west, east = candidates[candidates[:, 0].argsort()]
    length = np.linalg.norm(east - west)
    tangent = (east - west) / length
    outward = np.array([-tangent[1], tangent[0]])
    assert outward[1] > .95

    def planar_faces(mesh):
        xy = mesh[:, :, [0, 2]] - west
        faces = mesh[np.max(abs(xy @ outward), axis=1) < .002]
        projected = np.stack(((faces[:, :, [0, 2]] - west) @ tangent, faces[:, :, 1]), axis=-1)
        return faces, unary_union([p for triangle in projected if (p := Polygon(triangle)).area > 1e-8])

    wall_faces, visible = planar_faces(meshes[HOST + '-wall-finish'])
    collision_faces, solid = planar_faces(collision)
    samples = [(float(u), up) for u in np.linspace(length * .34, length * .66, 9)
               for up in (93, 94, 95, 96, 97, 98)]
    assert all(solid.covers(Point(p)) for p in samples)

    offsets = np.array([-2, -1, 0, .5, 1, 2, 3, 4, 6])
    points = (east + west) / 2 + offsets[:, None] * outward
    tile = next(t for t in manifest['tiles'] if t['id'] == 'r00_c02')
    bounds = np.array(tile['bounds_east_south_m'])
    assert np.all(points >= bounds[:2]) and np.all(points <= bounds[2:])
    terrain = TerrainFaces(bounds, np.load(GEOMETRY / 'terrain/r00_c02.npy'))
    return {
        'base_sha256': baseline_digest,
        'baseline': str(BASE),
        'manifest': str(GEOMETRY / 'manifest.json'),
        'coordinate_frame': 'Regional east, up, south meters unless specified.',
        'bounds_wsen': manifest['bounds_wsen'],
        'origin_east_up_south_m': origin.tolist(),
        'meters_per_stud': scale,
        'associated_meshes': [
            {'node': name, 'triangles': len(vertices),
             'bounds_east_up_south_m': [vertices.min(axis=(0, 1)).tolist(), vertices.max(axis=(0, 1)).tolist()]}
            for name, vertices in meshes.items()
        ],
        'south_collision_endpoints_east_south_m': [west.tolist(), east.tolist()],
        'south_chord_length_m': float(length),
        'south_chord_outward_east_south': outward.tolist(),
        'south_chord_planarity_tolerance_m': .002,
        'south_wall_finish_triangles_on_plane': len(wall_faces),
        'south_collision_triangles_on_plane': len(collision_faces),
        'probe_grid_along_chord_up_m': samples,
        'visible_wall_probe_hits': sum(visible.covers(Point(p)) for p in samples),
        'collision_probe_hits': sum(solid.covers(Point(p)) for p in samples),
        'terrain': {
            'tile': tile['id'], 'bounds_east_south_m': bounds.tolist(),
            'grid_spacing_east_south_m': terrain.spacing.tolist(),
            'probe_offset_from_chord_midpoint_m': offsets.tolist(),
            'probe_east_south_m': points.tolist(),
            'sampled_up_m': terrain.height(points).tolist(),
        },
    }


if __name__ == '__main__':
    (OUT / 'native-readback.json').write_text(json.dumps(inspect(), indent=2) + '\n')
