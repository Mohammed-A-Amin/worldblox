"""Check the upper surfaces of split seating solids against the graded preview."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from returns_fit import extract
from worldblox.campus_building_grade import feature_nodes, _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def run(folder,preview,grade,dataset):
    m=json.loads((folder/'manifest.json').read_bytes())
    scene=trimesh.load_scene(folder/'campus.glb',process=False)
    trial=trimesh.load_scene(preview/'campus.glb',process=False)
    owners=feature_nodes(scene,m['features'],None)
    grid=Grid(m['bounds_wsen']);buildings,_,_=load_map(grid,Path('.cache/osm'))
    origin=m['assembled_origin_east_up_south_m']
    out={}
    for fid,poly,_ in buildings:
        if not grade.get(fid,{}).get('blocks'):continue
        raw=extract(grid,poly,dataset,classes=(0,1,2,6,8))
        xy=raw[raw[:,3]==raw[:,4],:2]
        nets=[n for n in owners[fid] if n.endswith('_building')]
        lookup=mesh_heights(_world_mesh(trial,[fid+'_tier_trial'],origin),xy)
        packed=np.full(len(xy),np.nan)
        for name in nets:
            packed=np.fmax(packed,mesh_heights(_world_mesh(scene,[name],origin),xy))
        valid=np.isfinite(lookup)&np.isfinite(packed)
        delta=abs(lookup[valid]-packed[valid])
        out[fid]=dict(parts=len(nets),reference_positions=len(xy),shared_hits=int(valid.sum()),
                      hit_disagreements=int((np.isfinite(lookup)!=np.isfinite(packed)).sum()),
                      maximum_difference_m=float(delta.max()),over_1mm=int((delta>.001).sum()))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('folder','preview','grade','receipt'):p.add_argument(k,type=Path)
    p.add_argument('survey')
    a=p.parse_args()
    a.receipt.write_text(json.dumps(run(a.folder,a.preview,json.loads(a.grade.read_bytes()),a.survey),indent=2)+'\n')
