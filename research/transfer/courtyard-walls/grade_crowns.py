"""Compare the highest exported triangle in every inner court cell against the older flight."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers


def highest(path,xy,origin):
    scene=trimesh.load_scene(path,process=False)
    result=np.full(len(xy),np.nan)
    for name in scene.graph.nodes_geometry:
        transform,key=scene.graph[name]
        mesh=scene.geometry[key]
        if not np.allclose(transform[:3,:3],np.eye(3)):
            mesh=mesh.copy()
            mesh.apply_transform(transform)
            offset=origin
        else:
            offset=origin+transform[:3,3]
        lo,hi=mesh.bounds[:,[0,2]]+offset[[0,2]]
        use=np.all((xy>=lo)&(xy<=hi),axis=1)
        if use.any():
            result[use]=np.fmax(result[use],mesh_heights(mesh,xy[use]-offset[[0,2]])+offset[1])
    return result


def compare(base,out):
    manifest=json.loads((base/'manifest.json').read_bytes())
    grid=Grid(manifest['bounds_wsen'])
    survey=prepare_survey(grid,Path('.cache/worldblox'))
    buildings,_,_=load_map(grid,Path('.cache/osm'))
    court=Polygon(next(p.interiors[0] for f,p,t in buildings if f=='r18934')).buffer(-1)
    xy=raster_centers(court.bounds,1,(.5,.5))
    xy=xy[shapely.contains_xy(court,*xy.T)]
    origin=np.array(manifest['assembled_origin_east_up_south_m'])
    before,after=[highest(folder/'campus.glb',xy,origin) for folder in (base,out)]
    reference=survey.reference_surface(*xy.T)
    common=np.isfinite(reference)&np.isfinite(before)&np.isfinite(after)
    changed=abs(after-before)>.01
    rows={}
    for group,mask in [('all',common),('changed',common&changed),('unchanged',common&~changed)]:
        rows[group]=dict(sites=int(mask.sum()),mae_m=[float(abs(p[mask]-reference[mask]).mean()) for p in (before,after)],
            improved=int((abs(after[mask]-reference[mask])+.01<abs(before[mask]-reference[mask])).sum()),
            worsened=int((abs(before[mask]-reference[mask])+.01<abs(after[mask]-reference[mask])).sum()))
    return rows


if __name__=='__main__':
    print(json.dumps(compare(Path('build/berkeley-campus-brick-paving'),Path('build/berkeley-campus-court-crowns')),indent=2))
