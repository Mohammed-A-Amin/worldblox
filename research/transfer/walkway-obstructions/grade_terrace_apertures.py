"""Grade emitted apertures against independent pulse trajectories and nearby material hits."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon

from terrace_apertures import geometry
from terrace_rays import FLIGHTS
from worldblox.campus_building_grade import _world_mesh


def run(base,out):
    _,m,host,line,level=geometry()
    owner=next(f['owner'] for f in m['features'] if f['id']=='r6411209')
    tile=next(t for t in m['tiles'] if t['id']==owner)
    origin=np.array(m['assembled_origin_east_up_south_m'])
    meshes=[]
    for folder in (base,out):
        scene=trimesh.load_scene(folder/tile['glb'],process=False)
        node=next(n for n in scene.graph.nodes_geometry if '_r6411209_' in n and n.endswith('_building'))
        meshes.append(_world_mesh(scene,[node],origin+tile['translation_in_assembled_m']))
    front=host.difference(Polygon(line).buffer(-.25))
    report={}
    for flight in FLIGHTS:
        data=np.load(Path('build/evans-terrace-rays')/(flight+'.npz'))
        rays=data['rays'];xy=rays[:,:2]+rays[:,3:5]*(level+1.45-rays[:,2,None])
        xy=xy[shapely.contains_xy(front.buffer(-.10),*xy.T)]
        body=data['body'];body=body[shapely.contains_xy(front.buffer(.15),*body[:,:2].T)]
        points=np.column_stack((xy[:,0],np.full(len(xy),level+1.45),xy[:,1]))
        stats=[]
        for mesh in meshes:
            occupied=np.concatenate([mesh.contains(batch) for batch in np.array_split(points,max(1,len(points)//512))])
            _,dist,_=mesh.nearest.on_surface(body[:,[0,2,1]])
            stats.append(dict(ray_count=len(points),blocked=int(occupied.sum()),body_echoes=len(body),
                              echoes_near_surface=int(sum(dist<.25)),median_echo_distance_m=float(np.median(dist))))
        report[flight]=stats
    corners=np.asarray(line.simplify(.2).coords);center=np.array(line.centroid.coords[0])
    cameras=[];sides=[]
    for side,(a,b) in enumerate(zip(corners,corners[1:])):
        length=np.linalg.norm(b-a)
        if length<10:continue
        u=(b-a)/length;v=u[::-1]*[-1,1]
        if (a-center)@v<0:v=-v
        stations=np.arange(.5,length-.49,.25);xy=a+stations[:,None]*u
        eyes=np.column_stack((xy[:,0],np.full(len(xy),level+1.45),xy[:,1]))
        dirs=np.tile([v[0],0,v[1]],(len(xy),1))
        opens=[]
        for mesh in meshes:
            hits,ids,_=mesh.ray.intersects_location(eyes,dirs,multiple_hits=False)
            seen=np.ones(len(eyes),bool)
            seen[ids]=np.linalg.norm(hits-eyes[ids],axis=1)>6
            opens.append(seen)
        improved=opens[1]&~opens[0]
        sides.append(dict(side=side,samples=len(xy),before=int(opens[0].sum()),after=int(opens[1].sum())))
        if improved.any():
            # Fixed views of the largest contiguous newly exposed interval.
            ix=np.flatnonzero(improved)
            run=max(np.split(ix,1+np.flatnonzero(np.diff(ix)>1)),key=len)
            pt=xy[run[len(run)//2]]
            def point(xy,z):return (np.r_[xy[0],level+z,xy[1]]-origin).tolist()
            cameras.extend([dict(eye=point(pt+8*v+2*u,1.7),target=point(pt,1.55)),
                            dict(eye=point(pt-2*u,1.6),target=point(pt+4*v+u,1.55))])
    if cameras:(out/'cameras.json').write_text(json.dumps(cameras))
    report['frontage']=sides
    return report


if __name__=='__main__':
    import sys
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
