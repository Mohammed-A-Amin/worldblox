"""Probe the finished GLB normally to its wall at the pane, crossbar and surrounding cladding."""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh


def measure(folder,info,manifest,params):
    scene=trimesh.load_scene(folder/'campus.glb',process=False)
    a,b,n=[np.array(info[k]) for k in ('a','b','normal')]
    u=(b-a)/np.linalg.norm(b-a)
    st,top,w,h=params
    probes={}
    for label,ds,down in [('pane',.24*w,.2*h),('upright',0,.2*h),('wall',w,.2*h)]:
        xz=a+(st+ds)*u+n
        p=np.array([xz[0],top-down,xz[1]])-manifest['assembled_origin_east_up_south_m']
        ray=np.array([-n[0],0,-n[1]])
        nearest=10.
        for node in scene.graph.nodes_geometry:
            if 'w24025048' not in node:continue
            t,k=scene.graph[node]
            tri=scene.geometry[k].triangles+t[:3,3]
            e1,e2=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
            hv=np.cross(ray,e2);det=(hv*e1).sum(axis=1)
            inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1e-9)
            s=p-tri[:,0];q=np.cross(s,e1)
            x=inv*(s*hv).sum(axis=1);y=inv*(q@ray);dist=inv*(q*e2).sum(axis=1)
            sel=dist[(x>=0)&(y>=0)&(x+y<=1)&(dist>0)]
            if len(sel):nearest=min(nearest,sel.min())
        if nearest==10:raise ValueError('Probe missed host')
        probes[label]=round(float(nearest-1.),5)
    return probes


if __name__=='__main__':
    base,trial,man,profile,fit=map(Path,sys.argv[1:])
    rect=np.array([r['casement'] for r in json.loads(fit.read_bytes())])
    params=[np.median(v) for v in [rect[:,:2,0].mean(axis=1),rect[:,:2,1].mean(axis=1),abs(rect[:,0,0]-rect[:,1,0]),rect[:,:2,1].mean(axis=1)-rect[:,2:,1].mean(axis=1)]]
    print(json.dumps({label:measure(folder,json.loads(profile.read_bytes()),json.loads(man.read_bytes()),params) for label,folder in [('original',base),('casement',trial)]},indent=2))
