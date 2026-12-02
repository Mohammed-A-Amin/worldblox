"""Score the position and direction of roof steps across adjacent native raster cells."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def grade(base, trial, fid):
    manifest=json.loads((base/'manifest.json').read_bytes())
    grid=Grid(manifest['bounds_wsen'])
    survey=prepare_survey(grid,Path('.cache/worldblox'))
    buildings,_,_=load_map(grid,Path('.cache/osm'))
    poly=next(p for k,p,t in buildings if k==fid)
    xy,_=survey.surface_observations(poly.bounds)
    inner=poly.buffer(-.4)
    starts=[];ends=[]
    for delta in [(1,0),(0,1)]:
        use=shapely.contains_xy(inner,*xy.T)&shapely.contains_xy(inner,*(xy+delta).T)
        starts.extend(xy[use]);ends.extend(xy[use]+delta)
    a,b=np.asarray(starts),np.asarray(ends)
    ref=survey.reference_surface(*b.T)-survey.reference_surface(*a.T)
    result={}
    for group,path in [('original',base),('terraces',trial)]:
        scene=trimesh.load_scene(path/'campus.glb',process=False)
        n,=[n for n in scene.graph.nodes_geometry if '_'+fid+'_' in n and n.endswith('_building')]
        t,k=scene.graph[n]
        mesh=scene.geometry[k]
        off=np.array(manifest['assembled_origin_east_up_south_m'])+t[:3,3]
        output=mesh_heights(mesh,b-off[[0,2]])-mesh_heights(mesh,a-off[[0,2]])
        use=np.isfinite(ref+output)
        observed=abs(ref[use])>2
        predicted=abs(output[use])>2
        matched=np.count_nonzero(observed & predicted & (np.sign(output[use])==np.sign(ref[use])))
        result[group]=dict(pairs=int(use.sum()),reference_steps=int(observed.sum()),mesh_steps=int(predicted.sum()),
                           correct_signed_steps=int(matched),precision=float(matched/predicted.sum()),recall=float(matched/observed.sum()))
    return result


if __name__=='__main__':
    print(json.dumps(grade(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),indent=2))
