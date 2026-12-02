"""Replay all walk probes on the packaged campus and resolve coarse corner intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from walk_readback import inspect
from worldblox.campus_building_grade import _world_mesh,feature_nodes


def run(package,trial,receipt):
    m=json.loads((package/'manifest.json').read_bytes())
    scene=trimesh.load_scene(package/'campus.glb',process=False)
    origin=np.array(m['assembled_origin_east_up_south_m'])
    owners=feature_nodes(scene,m['features'],None)
    result={}
    for row in receipt.values():
        host=_world_mesh(scene,[n for n in owners[row['feature']] if n.endswith('_building')],origin)
        for way in row['composed']:
            probes=np.load(trial/(way+'-probes.npy'))
            grade=inspect(scene,origin,host,probes)
            for jump in grade['large_changes']:
                xy=np.array(jump['xy'])
                distance=np.linalg.norm(xy[1]-xy[0])
                n=1+int(np.ceil(distance/.05))
                # Resample this same physical segment so a long outside corner is not scored as one step.
                trace=np.linspace(xy[0],xy[1],n)
                y=np.linspace(*jump['predicted'],n)
                low=np.tile(np.column_stack((trace[:,0],y+.35,trace[:,1])),(3,1))
                q=np.concatenate([low+[0,h,0] for h in (0,.75,1.30)])
                fine=inspect(scene,origin,host,q)
                jump.update(distance_m=float(distance),spacing_m=float(distance/(n-1)),fine_samples=n,
                            fine_max_change_m=fine['max_adjacent_change_m'],body_hits=fine['measured_body_hits'])
            result[way]=grade
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('package','trial','grade','output'):p.add_argument(k,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.package,a.trial,json.loads(a.grade.read_bytes())),indent=2)+'\n')
