"""Measure overlapping pavement on both reopened campus assemblies in a common map frame."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _service_junction_surface


def compare(before, after):
    dirs = [before, after]
    manifests = [json.loads((p/'manifest.json').read_bytes()) for p in dirs]
    grid = Grid(manifests[0]['bounds_wsen'])
    _, scenery, _ = load_map(grid, Path('.cache/osm'))
    scenes = [trimesh.load_scene(d/'campus.glb', process=False) for d in dirs]
    changed = [x['id'] for x,y in zip(*(m['tiles'] for m in manifests), strict=True)
               if x['sha256'] != y['sha256']]
    rows = []
    for f in scenery.features:
        if f.tags.get('highway') != 'service':
            continue
        cut = f.geometry.difference(_service_junction_surface(f, scenery, f.geometry)).intersection(grid.polygon)
        if cut.area < .1:
            continue
        x,z = np.meshgrid(np.arange(np.floor(cut.bounds[0]),cut.bounds[2],.4),
                          np.arange(np.floor(cut.bounds[1]),cut.bounds[3],.4))
        xy = np.column_stack([x.ravel(),z.ravel()])
        xy = xy[shapely.contains_xy(cut.buffer(-.05),*xy.T)]
        tiles = [t.key for t in grid.tiles() if t.polygon.intersects(cut)]
        row = dict(way=f.id,tiles=tiles,probes=len(xy))
        for label,scene,m in zip(('before','after'),scenes,manifests,strict=True):
            for material in ('asphalt','concrete'):
                hits = np.zeros(len(xy), dtype=bool)
                for name in scene.graph.nodes_geometry:
                    if not any(name.startswith(t+'_'+material+'_') for t in tiles):
                        continue
                    trans,key = scene.graph[name]
                    assert np.allclose(trans[:3,:3],np.eye(3))
                    off = trans[:3,3]+np.array(m['assembled_origin_east_up_south_m'])
                    hits |= np.isfinite(mesh_heights(scene.geometry[key],xy-off[[0,2]]))
                row[label+'_'+material]=int(hits.sum())
        rows.append(row)
    return dict(changed_tiles=changed,sites=rows)


if __name__=='__main__':
    print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2))
