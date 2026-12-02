"""Trace a small grid of rays from an actual walking camera into the exported GLB."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh


def hits(folder):
    view=json.loads((folder/'cameras.json').read_text())[0]
    p=np.array(view['eye'])
    forward=np.array(view['target'])-p
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,1.,0.])
    right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    rays=[forward+x*right+y*up for y in (.28,0,-.28) for x in (-.55,-.275,0,.275,.55)]
    rays=np.array(rays)
    rays/=np.linalg.norm(rays,axis=1)[:,None]
    distances=np.full(len(rays),100.)
    names=['']*len(rays)
    scene=trimesh.load_scene(folder/'campus.glb',process=False)
    for n in scene.graph.nodes_geometry:
        t,k=scene.graph[n]
        m=scene.geometry[k]
        origin=p-t[:3,3]
        delta=np.maximum(np.maximum(m.bounds[0]-origin,origin-m.bounds[1]),0)
        if np.linalg.norm(delta)>100:continue
        tri=m.triangles
        a,b=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
        s=origin-tri[:,0]
        q=np.cross(s,a)
        for i,r in enumerate(rays):
            h=np.cross(r,b)
            det=np.einsum('ij,ij->i',a,h)
            inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1e-9)
            u=inv*np.einsum('ij,ij->i',s,h)
            v=inv*(q@r)
            d=inv*np.einsum('ij,ij->i',b,q)
            match=d[(u>=0)&(v>=0)&(u+v<=1)&(d>.01)&(d<distances[i])]
            if len(match):
                distances[i]=match.min()
                names[i]=n
    return [dict(node=n,distance_m=round(d,2),hit=(p+d*r).tolist()) for n,d,r in zip(names,distances,rays)]


if __name__=='__main__':
    print(json.dumps(hits(Path(sys.argv[1])),indent=2))
