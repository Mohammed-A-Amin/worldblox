import xml.etree.ElementTree as ET
import json
from pathlib import Path

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import field, group_bytes, open_mapping
from native_doe_north_portico import _native_blob
from worldblox.grid import Grid
from worldblox.terrain import TerrainFaces

OUT = Path(__file__).resolve().parent
RELEASE = OUT.parents[1] / 'ground-photo-campus-v20-verified'
SOURCE = RELEASE / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
GEOMETRY = RELEASE / 'Rebuilt/geometry'
HOST = 'r03_c03_w24025425_0_0_0_building'


def measure(mapping, meta):
    manifest = json.loads((GEOMETRY / 'manifest.json').read_text())
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    scale = manifest['meters_per_stud']
    assert scale == meta['metersPerStud'] == .28
    grid = Grid(manifest['bounds_wsen'], manifest['tile_size_m'])
    osm = json.loads((OUT / 'osm.json').read_text())['elements']
    points = {row['id']: np.array(grid.project(row['lon'], row['lat']))
              for row in osm if row['type'] == 'node'}
    host = next(row for row in meta['meshes'] if row['node'] == HOST + '-wall-finish')
    blob = _native_blob(ET.fromstring(group_bytes(mapping, 'Geometry', host['key'])))
    faces = (geometry_columns(host, blob)[0] + host['center']) * scale + origin
    return manifest, origin, scale, points, faces


if __name__ == '__main__':
    with open_mapping(SOURCE) as mapping:
        manifest, origin, scale, points, faces = measure(mapping, field(mapping, 'manifest')[2])
    entry = points[14023371980]
    south = points[260551357]
    north = points[3205736337]
    axis = (north - south) / np.linalg.norm(north - south)
    outward = np.array([-axis[1], axis[0]])
    local = faces - [entry[0], origin[1], entry[1]]
    lateral = local[..., (0, 2)] @ axis
    depths = local[..., (0, 2)] @ outward
    tile = next(tile for tile in manifest['tiles'] if tile['id'] == 'r03_c03')
    bounds = tile['bounds_east_south_m']
    surface = TerrainFaces(bounds, np.load(GEOMETRY / 'terrain/r03_c03.npy'))
    print('entry', entry, 'ends', north, south, 'axis', axis, 'outward', outward)
    print('end offsets', (north-entry) @ axis, (south-entry) @ axis, (north-entry) @ outward)
    print('grades', surface.height(entry + np.array([.1,.25,.5,1,2])[:,None] * outward))
    select = (lateral.min(1) < 3) & (lateral.max(1) > -3) & (depths.min(1) < 1) & (depths.max(1) > -.5)
    for i in np.flatnonzero(select):
        print(i, np.round(lateral[i],3), np.round(depths[i],3), np.round(faces[i,:,1],3))
