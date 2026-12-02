"""Compare exported roof heights against a separate flight at the same deck locations."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from accessible_roof_deck import deck_samples
from covered_route_portals import FLIGHTS
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights
from worldblox.campus_building_grade import _world_mesh


def grade(before,after):
    manifests=[json.loads((p/'manifest.json').read_bytes()) for p in (before,after)]
    scenes=[trimesh.load_scene(p/'campus.glb',process=False) for p in (before,after)]
    grid=Grid(manifests[1]['bounds_wsen'])
    buildings,_,_=load_map(grid,Path('.cache/osm'))
    footprints={k:poly for k,poly,_ in buildings}
    results={}
    for f in manifests[1]['features']:
        fit=f['pieces'][0].get('walking_deck',{})
        if fit.get('status')!='fitted':continue
        fid=f['id']
        held,upper=deck_samples(grid,footprints[fid],FLIGHTS[1],fit['plane'][2])
        grades=[]
        for sc,m in zip(scenes,manifests):
            names=[k for k in sc.graph.nodes_geometry if '_'+fid+'_' in k and k.endswith('_building')]
            mesh=_world_mesh(sc,names,np.array(m['assembled_origin_east_up_south_m']))
            z=mesh_heights(mesh,held[:,:2]);error=abs(z-held[:,2])
            elevated=abs(mesh_heights(mesh,upper[:,:2])-upper[:,2])
            grades.append(dict(held=len(held),covered=int(np.isfinite(z).sum()),within_25cm=int(np.sum(error<.25)),
                               mae_m=float(np.nanmean(error)),upper=len(upper),upper_within_25cm=int(sum(elevated<.25))))
        results[fid]=dict(before=grades[0],after=grades[1])
    return results


if __name__=='__main__':print(json.dumps(grade(*map(Path,sys.argv[1:])),indent=2))
