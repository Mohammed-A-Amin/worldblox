"""Verify that mounted rail geometry and the building both contain each bracket tip."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh


def check(base,records,edges):
    m=json.loads((base/'manifest.json').read_bytes());o=np.array(m['assembled_origin_east_up_south_m'])
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    result=[]
    for r,e in zip(json.loads(records.read_bytes()),json.loads(edges.read_bytes()),strict=True):
        xy=np.array([b['tip'] for b in r['side_mounts']])
        if not len(xy):continue
        deck=next(f['pieces'][0]['surveyed_roof_deck'] for f in m['features'] if f['id']==e['feature'])
        z=(xy-deck['center'])@deck['plane'][:2]+deck['plane'][2]-.11
        points=np.column_stack((xy[:,0],z,xy[:,1]))
        body=_world_mesh(scene,[n for n in scene.graph.nodes_geometry if '_'+e['feature']+'_' in n and n.endswith('_building')],o)
        rail=_world_mesh(scene,[n for n in scene.graph.nodes_geometry if f"_edge-{r['run']}-" in n and n.endswith('_deck_edge')],o)
        result.append(dict(run=r['run'],mounts=len(points),inside_both=int(sum(body.contains(points)&rail.contains(points))),
                           max_reach_m=max(v['reach'] for v in r['side_mounts'])))
    return result


if __name__=='__main__':print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2))
