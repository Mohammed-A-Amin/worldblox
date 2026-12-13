"""Read packed V20 triangles intersecting the mapped GPB passage."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import field, group_bytes, open_mapping
from native_doe_north_portico import _native_blob
from worldblox.grid import Grid

OUT = Path(__file__).resolve().parent
RELEASE = OUT.parents[1] / 'ground-photo-campus-v20-verified'
BASE = RELEASE / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
HOST = 'r01_c01_w24024685_0_0_0_building'
ANCHOR = np.array([223.13927320102465, 230.12396622330448])
AXIS = np.array([-0.9975619125597922, 0.06978703755031875])

def corners(mapping, info, scale):
    blob = _native_blob(ET.fromstring(group_bytes(mapping, 'Geometry', info['key'])))
    return (geometry_columns(info, blob)[0] + info['center']) * scale

def passage(manifest):
    grid = Grid(manifest['bounds_wsen'])
    xml = ET.parse(OUT / 'osm-passage.xml')
    nodes = {n.get('id'): n for n in xml.findall('node')}
    points = np.array([grid.project(float(nodes[n.get('ref')].get('lon')),
                                   float(nodes[n.get('ref')].get('lat')))
                       for n in xml.findall('way/nd')])[::-1]
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    return points, origin

def hits(triangles, start, end):
    direction = end - start
    edge1, edge2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    p = np.cross(direction, edge2)
    det = np.einsum('ij,ij->i', edge1, p)
    valid = np.abs(det) > 1e-9
    inverse = np.divide(1, det, out=np.zeros_like(det), where=valid)
    t = start - triangles[:, 0]
    u = np.einsum('ij,ij->i', t, p) * inverse
    q = np.cross(t, edge1)
    v = (q @ direction) * inverse
    along = np.einsum('ij,ij->i', edge2, q) * inverse
    keep = valid & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8) & (along >= 0) & (along <= 1)
    return np.round(np.sort(along[keep]) * np.linalg.norm(direction), 7).tolist()

def readback(path):
    manifest = json.loads((RELEASE / 'Rebuilt/geometry/manifest.json').read_text())
    points, origin = passage(manifest)
    south, north = points[[0, -1]] - origin[[0, 2]]
    axis = north - south
    axis /= np.linalg.norm(axis)
    grade = [18.6, 19.6, 20.2, 20.7, 21.1]
    readback = {}
    with open_mapping(path) as mapping:
        _, _, meta = field(mapping, 'manifest')
        for info in meta['meshes']:
            if HOST not in info['node']:
                continue
            triangles = corners(mapping, info, meta['metersPerStud'])
            readback[info['node']] = dict(
                faces=len(triangles),
                runtime_flags={key: info.get(key) for key in ('walkable', 'collisionOnly', 'doubleSided')},
                bounds_stud=[(triangles.min(axis=(0, 1))/meta['metersPerStud']).tolist(),
                             (triangles.max(axis=(0, 1))/meta['metersPerStud']).tolist()],
                hits_from_1m_south_at_local_y_m={
                    str(h): hits(triangles, np.insert(south - axis, 1, h), np.insert(north + axis, 1, h))
                    for h in grade},
            )
    return dict(origin_east_up_south_m=origin.tolist(), bounds_wsen=manifest['bounds_wsen'],
                scale=meta['metersPerStud'], osm_projected_east_south_m=points.tolist(),
                mapped_south_station_m=float((points[0] - ANCHOR) @ AXIS), meshes=readback)

if __name__ == '__main__':
    print(json.dumps(readback(BASE), indent=2))
