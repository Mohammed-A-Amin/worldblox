"""Grade held-flight echoes against the reopened tile, retaining existing occluding geometry."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from part_roof_heights import FLIGHTS,mesh_heights


def top(scene,xy,origin):
    local=xy-origin[[0,2]]
    h=np.full(len(xy),np.nan)
    for node in scene.graph.nodes_geometry:
        tr,key=scene.graph[node];mesh=scene.geometry[key];off=tr[:3,3]
        if not np.allclose(tr[:3,:3],np.eye(3)):raise ValueError(node)
        lo,hi=mesh.bounds[:,[0,2]]+off[[0,2]]
        inside=((local>=lo)&(local<=hi)).all(axis=1)
        if inside.any():
            h[inside]=np.fmax(h[inside],mesh_heights(mesh,local[inside]-off[[0,2]])+off[1]+origin[1])
    return h


def grade(base):
    root=Path('build/wall-projection-transfer')
    manifest=json.loads((base/'manifest.json').read_bytes())
    records=json.loads(Path('research/transfer/entrance-relief/wall-projection-transfer.json').read_bytes())
    grades=[]
    for r in records:
        if not r['candidates']:continue
        tile=next(t for t in manifest['tiles'] if t['id']==r['owner'])
        origin=np.array(manifest['assembled_origin_east_up_south_m'])+tile['translation_in_assembled_m']
        scene=trimesh.load_scene(base/tile['glb'],process=False)
        held=np.load(root/(r['id']+'-'+FLIGHTS[1]+'.npz'))['points']
        for c in r['candidates']:
            g=shapely.from_wkb((root/(c['key']+'.wkb')).read_bytes())
            p=held[shapely.contains_xy(g,*held[:,:2].T)]
            if not len(p):continue
            existing=top(scene,p[:,:2],origin)
            plane=c['plane'];projected=(p[:,:2]-c['origin'])@plane[:2]+plane[2]
            after=np.fmax(existing,projected)
            grades.append(dict(key=c['key'],name=r['name'],pairs=len(p),before_hits=int((abs(existing-p[:,2])<=.25).sum()),
                               candidate_hits=int((abs(after-p[:,2])<=.25).sum()),median_top_gain_m=float(np.nanmedian(after-existing)),
                               before_mae=float(np.nanmean(abs(existing-p[:,2]))),candidate_mae=float(np.nanmean(abs(after-p[:,2])))))
    return grades


if __name__=='__main__':
    import sys
    print(json.dumps(grade(Path(sys.argv[1])),indent=2))
