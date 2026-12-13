import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from benchmark_native import geometry_columns
from merge_checked_native import field, group_bytes, index_layout, layout, open_mapping
from native_doe_north_portico import _native_blob
from worldblox.grid import Grid

OUT = Path(__file__).resolve().parent
RELEASE = OUT.parents[1] / 'ground-photo-campus-v21-verified'
BASE = RELEASE / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
MANIFEST = RELEASE / 'Rebuilt/geometry/manifest.json'
ANNEX = 'r02_c04_w24024508_0_0_0_building-wall-finish'
DOE = 'r02_c04_r21101411_0_0_0_building-wall-finish'
GROUND = 'r02_c04_ground'
config = json.loads(MANIFEST.read_text())
ORIGIN = np.array(config['assembled_origin_east_up_south_m'])
SCALE = config['meters_per_stud']
grid = Grid(config['bounds_wsen'])
nodes = {n.get('id'): grid.project(float(n.get('lon')), float(n.get('lat')))
         for n in ET.parse(OUT / 'annex-osm.xml').findall('node')}
WEST = np.asarray(nodes['430086583'])
EAST = np.asarray(nodes['2687928600'])
WIDTH = float(np.linalg.norm(EAST - WEST))
AXIS = (EAST - WEST) / WIDTH
NORMAL = np.array([-AXIS[1], AXIS[0]])

def anchor(station, elevation, outward=0):
    x, z = WEST + station * AXIS + outward * NORMAL
    return np.array([x, elevation, z])

def triangles(mapping, row):
    raw = _native_blob(ET.fromstring(group_bytes(mapping, 'Geometry', row['key'])))
    return (geometry_columns(row, raw)[0] + row['center']) * SCALE + ORIGIN

def hits(tri, start, direction):
    edge_a, edge_b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    p = np.cross(direction, edge_b)
    det = np.einsum('ij,ij->i', edge_a, p)
    inv = np.divide(1, det, where=np.abs(det) > 1e-10, out=np.zeros_like(det))
    source = start - tri[:, 0]
    u = np.einsum('ij,ij->i', source, p) * inv
    q = np.cross(source, edge_a)
    v = (q @ direction) * inv
    t = np.einsum('ij,ij->i', edge_b, q) * inv
    select = (np.abs(det) > 1e-10) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t >= -1e-6)
    return np.sort(t[select])

def wall_depth(tri, s, y):
    return 3 - hits(tri, anchor(s, y, 3), -np.insert(NORMAL, 1, 0))

if __name__ == '__main__':
    with open_mapping(BASE) as source:
        _, _, meta = field(source, 'manifest')
        targets = {row['node']: triangles(source, row) for row in meta['meshes']
                   if row['node'] in (ANNEX, DOE, GROUND, 'r02_c04_w24024508_0_1_0_mapped_doors')}
        print('frame', WEST, EAST, WIDTH, NORMAL)
        door = targets['r02_c04_w24024508_0_1_0_mapped_doors'].reshape(-1,3)
        print('door verts', sorted(set(map(tuple, np.round(np.column_stack(((door[:,(0,2)]-WEST)@AXIS,door[:,1],(door[:,(0,2)]-WEST)@NORMAL)),3)))))
        for s in range(1,11):
            print('station',s,'grade',[(130-hits(targets[GROUND],anchor(s,130,d),[0,-1,0])).round(3).tolist() for d in (.15,1,3)],'wall',
                  [(y, wall_depth(targets[ANNEX],s,y)[:2].round(3).tolist()) for y in (87,88,89,90,91,92,93,94,95,96,97)])
        for key, (_, r) in index_layout(layout(source)).items():
            if 'w24024508' in key:
                pos=np.array(r.get('position',r.get('center',[0,0,0])))
                print(key, str(r)[:450]) if 'entry' in key or 'door' in key else None
