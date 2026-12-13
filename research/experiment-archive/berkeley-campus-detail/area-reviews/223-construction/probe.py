import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from benchmark_native import geometry_columns
from merge_checked_native import field, group_bytes, open_mapping
from native_doe_north_portico import _native_blob
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

OUT = Path(__file__).resolve().parent
RELEASE = OUT.parents[1] / 'ground-photo-campus-v21-verified'
BASE = RELEASE / 'Roblox Studio/Campus/Berkeley Campus - Ground Photo Detail.rbxlx'
MANIFEST = RELEASE / 'Rebuilt/geometry/manifest.json'
OSM = Path('.cache/osm/a34cccfeb0fa9cfd8466a8b1.json')
M = json.loads(MANIFEST.read_text())
ORIGIN = np.array(M['assembled_origin_east_up_south_m'])
SCALE = M['meters_per_stud']
grid = Grid(M['bounds_wsen'])
elements = json.loads(OSM.read_text())['elements']
way = next(x for x in elements if x['type'] == 'way' and x['id'] == 24025052)
nodes = {x['id']: x for x in elements if x['type'] == 'node' and x['id'] in way['nodes']}
points = np.array([grid.project(nodes[i]['lon'], nodes[i]['lat']) for i in way['nodes']])
a, middle, b = points[11:14]
U = (b-a) / np.linalg.norm(b-a)
V = np.array([-U[1], U[0]])

def corners(mapping, row):
    return geometry_columns(row, _native_blob(ET.fromstring(group_bytes(mapping, 'Geometry', row['key']))))

def local(world):
    delta = world[..., [0, 2]] - a
    return np.stack([delta @ U, world[..., 1], delta @ V], axis=-1)

def main():
    print(a, b, U, V, 'span', np.linalg.norm(b-a), 'middle deviation', (middle-a) @ V)
    ground = []
    with open_mapping(BASE) as place:
        for row in field(place,'manifest')[2]['meshes']:
            n = row['node']
            if 'w24025052' not in n and 'r01_c08_ground' not in n: continue
            world = (corners(place,row)[0] + row['center']) * SCALE + ORIGIN
            coords = local(world)
            if n.endswith('_ground'):
                if row.get('walkable'):
                    ground.extend(world)
                continue
            keep = ((abs(coords[..., 2]) < .2).all(1) & (coords[...,0] > -.15).all(1)
                    & (coords[...,0] < 28.9).all(1))
            print(n, keep.sum())
            if not keep.any(): continue
            print('min/max',coords[keep].min((0,1)), coords[keep].max((0,1)))
            for y in [127,129,130,131,132,133,134,136,138]:
                bins = np.arange(.25,28.8,.5)
                triangles = coords[keep][:,:,[0,2,1]]
                floor = SimpleNamespace(vertices=triangles.reshape(-1,3),
                                        faces=np.arange(triangles.size//3).reshape(-1,3))
                hits=mesh_heights(floor,np.c_[bins,np.full(len(bins),y)])
                print(y,''.join('#' if np.isfinite(h) else '.' for h in hits))
    g=np.array(ground)
    print('ground faces',len(g))
    mesh = SimpleNamespace(vertices=g.reshape(-1,3),faces=np.arange(g.size//3).reshape(-1,3))
    for v in [.15, .5, 1, 2, 3, 4]:
        coords = a + np.arange(1,29)[:,None]*U + v*V
        print(v, np.round(mesh_heights(mesh,coords),2))

if __name__ == '__main__':
    main()
