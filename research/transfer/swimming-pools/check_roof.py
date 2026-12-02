"""Grade the serialized roof separately at abrupt height changes and on flatter areas."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
import shapely

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def check(base, candidate, ident):
    manifest = json.loads((base/'manifest.json').read_bytes())
    grid = Grid(manifest['bounds_wsen'])
    buildings,_,_ = load_map(grid, Path('.cache/osm'))
    poly = next(p for k,p,t in buildings if k == ident)
    survey = prepare_survey(grid,Path('.cache/worldblox'))
    xy,_ = survey.surface_observations(poly.bounds)
    xy = xy[shapely.contains_xy(poly.buffer(-.4),*xy.T)]
    ref = survey.reference_surface(*xy.T)
    probes = np.stack([survey.reference_surface(*(xy+d).T) for d in [[1,0],[-1,0],[0,1],[0,-1]]])
    jump = np.any(np.abs(probes-ref)>2,axis=0)
    result = {}
    for label,path in [('before',base),('after',candidate)]:
        scene = trimesh.load_scene(path/'campus.glb',process=False)
        name, = [n for n in scene.graph.nodes_geometry if '_'+ident+'_' in n and n.endswith('_building')]
        transform,key = scene.graph[name]
        mesh = scene.geometry[key].copy()
        mesh.apply_translation(transform[:3,3]+np.array(manifest['assembled_origin_east_up_south_m']))
        h = mesh_heights(mesh,xy)
        err = abs(h-ref)
        groups = {}
        for group,mask in [('all',np.isfinite(ref)),('height_break',jump),('other',~jump)]:
            vals = err[mask & np.isfinite(err)]
            groups[group] = dict(pairs=len(vals),mae=float(vals.mean()),p90=float(np.percentile(vals,90)))
        mesh.merge_vertices(merge_tex=True,merge_norm=True)
        groups['welded_float32'] = dict(watertight=mesh.is_watertight, volume=mesh.is_volume,
            sub_mm2_faces=int((mesh.area_faces < 1e-6).sum()))
        result[label]=groups
    return result


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),indent=2))
