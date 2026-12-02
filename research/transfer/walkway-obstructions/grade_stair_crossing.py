"""Check the stair itself at walking height as well as the intersecting gallery."""
import json
from pathlib import Path

import numpy as np
import trimesh

from walk_readback import inspect
from worldblox.campus_building_grade import _world_mesh


def grade(extra=None):
    root=Path(__file__).parent
    stair=json.loads((root/'evans-stair-ownership.json').read_bytes())
    trial=json.loads((root/'evans-anchor-trial.json').read_bytes())
    a,b=np.array(stair['ends'])
    along=np.linspace(0,1,len(stair['treads']),endpoint=False)+.5/len(stair['treads'])
    center=a+along[:,None]*(b-a)
    normal=(b-a)[::-1]*[-1,1]/np.linalg.norm(b-a)
    xy=np.concatenate([center+offset*normal for offset in (-.35,0,.35)])
    result={}
    cases=[('campus-evans-covered-ring',[t['top_m'] for t in stair['treads']]),('campus-evans-stair-anchor',trial['levels_m']),('campus-evans-stair-link',trial['levels_m'])]
    if extra:
        _,m=extra
        cases.append((extra[0],json.loads(m.read_bytes())['levels_m']))
    for folder,levels in cases:
        p=Path('build')/folder
        m=json.loads((p/'manifest.json').read_bytes())
        origin=np.array(m['assembled_origin_east_up_south_m'])
        scene=trimesh.load_scene(p/'campus.glb',process=False)
        host=_world_mesh(scene,[n for n in scene.graph.nodes_geometry if '_r6411209_' in n and n.endswith('_building')],origin)
        probes=np.concatenate([np.column_stack((xy[:,0],np.tile(levels,3)+h,xy[:,1])) for h in (.35,1.1,1.65)])
        result[folder]=inspect(scene,origin,host,probes)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate',nargs=2,metavar=('BUILD_NAME','PROFILE'))
    extra=p.parse_args().candidate
    print(json.dumps(grade((extra[0],Path(extra[1])) if extra else None),indent=2))
