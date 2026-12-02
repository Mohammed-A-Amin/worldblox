"""Check the bottom corners of generated supports against the underlying deck meshes."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh


def run(base,edges):
    m=json.loads((base/'manifest.json').read_bytes())
    sc=trimesh.load_scene(base/'campus.glb',process=False)
    rows=json.loads(edges.read_bytes());origin=np.array(m['assembled_origin_east_up_south_m'])
    decks=_world_mesh(sc,[n for n in sc.graph.nodes_geometry if n.endswith('_building') and any('_'+r['feature']+'_' in n for r in rows)],origin)
    report=[]
    for i,r in enumerate(rows):
        fit=next(f['pieces'][0]['surveyed_roof_deck'] for f in m['features'] if f['id']==r['feature'])
        rail=_world_mesh(sc,[n for n in sc.graph.nodes_geometry if f'_edge-{i}-' in n and n.endswith('_deck_edge')],origin)
        pts=np.unique(rail.vertices,axis=0);z0=(pts[:,[0,2]]-fit['center'])@fit['plane'][:2]+fit['plane'][2]
        feet=pts[abs(pts[:,1]-z0)<.04]
        starts=feet+[0,.12,0]
        loc,ids,_=decks.ray.intersects_location(starts,np.tile([0,-1.,0],(len(feet),1)),multiple_hits=False)
        near=sum(abs(loc[:,1]-feet[ids,1])<.05)
        report.append(dict(run=i,corners=len(feet),corners_with_deck=int(near)))
    return report

if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
