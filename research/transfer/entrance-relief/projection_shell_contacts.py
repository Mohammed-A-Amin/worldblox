"""Measure actual three-dimensional clearance between surveyed roof patches and their host meshes."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh


def measure(base,grades):
    m=json.loads((base/'manifest.json').read_bytes())
    results=[]
    for row in json.loads(grades.read_bytes()):
        if not row.get('installed'):continue
        tile=next(t for t in m['tiles'] if t['id']==row['owner'])
        scene=trimesh.load_scene(base/tile['glb'],process=False)
        def transformed(node):
            transform,key=scene.graph[node];mesh=scene.geometry[key].copy()
            mesh.apply_transform(transform)
            return mesh
        hosts=[transformed(n) for n in scene.graph.nodes_geometry if '_'+row['id']+'_' in n and n.endswith('_building')]
        if not hosts:continue
        host=trimesh.util.concatenate(hosts)
        patch=transformed(row['owner']+'_'+row['key'])
        tri=patch.faces[patch.face_normals[:,1]>.35]
        edge=tri[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        _,idx,count=np.unique(np.sort(edge,axis=1),axis=0,return_counts=True,return_index=True)
        sides=patch.vertices[edge[idx[count==1]]]
        a,b=sides[:,0],sides[:,1];mid=(a+b)/2
        _,dist,_=trimesh.proximity.closest_point(host,mid)
        inside=host.contains(mid)
        dist[inside]=0
        length=np.linalg.norm(b-a,axis=1)
        results.append(dict(name=row['name'],key=row['key'],perimeter_m=float(length.sum()),
                            contact_10cm_m=float(length[dist<=.10].sum()),
                            near_10_to_75cm_m=float(length[(dist>.10)&(dist<=.75)].sum()),
                            min_distance_m=float(dist.min()),median_distance_m=float(np.median(dist))))
    return results


if __name__=='__main__':
    print(json.dumps(measure(*map(Path,sys.argv[1:])),indent=2))
