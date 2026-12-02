"""Cut a same-grade driveway slab where it overlaps a mapped through street."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import shapely
import trimesh

from worldblox.grid import Grid
from worldblox.mapdata import load_map

sys.path.append(str(Path(__file__).resolve().parents[1] / 'world-feature-inventory'))
from package_hedges import RoofAssembly, set_mesh


def run(source, reference, output):
    manifest = json.loads((reference / 'manifest.json').read_bytes())
    grid = Grid(manifest['bounds_wsen'])
    _, scenery, _ = load_map(grid, Path('.cache/osm'))
    features = {f.id: f for f in scenery.features}
    driveway = features['w1082022438']
    street = shapely.union_all([features[k].geometry for k in ('w22016936', 'w184876631')])
    overlap = street.intersection(driveway.geometry)
    name = 'r00_c04_concrete_2'
    scene = trimesh.load_scene(source / 'campus.glb', process=False)
    transform, key = scene.graph[name]
    mesh = scene.geometry[key]
    offset = np.array(manifest['assembled_origin_east_up_south_m']) + transform[:3, 3]
    # Extend the cut past the service polygon edge to avoid millimetre slivers.
    footprint = overlap.buffer(.005)
    cutter = trimesh.creation.extrude_polygon(footprint, height=mesh.extents[1]+2)
    cutter.vertices = np.column_stack((cutter.vertices[:,0]-offset[0],
                                      cutter.vertices[:,2]+mesh.bounds[0,1]-1,
                                      cutter.vertices[:,1]-offset[2]))
    cutter.invert()
    color = np.unique(mesh.visual.vertex_colors, axis=0)
    assert len(color) == 1
    mesh.merge_vertices()
    pieces = []
    affected = 0
    for component in mesh.split(only_watertight=False, repair=False):
        if np.any(component.bounds[0] > cutter.bounds[1]) or np.any(component.bounds[1] < cutter.bounds[0]):
            pieces.append(component)
            continue
        result = trimesh.boolean.difference([component, cutter], engine='manifold')
        affected += 1
        pieces.append(result)
    result = trimesh.util.concatenate(pieces)
    result.visual.vertex_colors = color[0]
    assembly = RoofAssembly((source/'campus.glb').read_bytes())
    set_mesh(assembly, name, result)
    output.mkdir()
    assembly.write(output/'campus.glb')
    shutil.copyfile(source/'cameras.json', output/'cameras.json')
    print('overlap m2', overlap.area, 'components tested', affected)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
