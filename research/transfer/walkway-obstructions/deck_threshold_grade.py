"""Sample the physical exterior approach, perpendicular to the closed door."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh


def check(base,door):
    row=door
    q,n,a=map(np.array,[row['origin'],row['normal'],row['axis']])
    offsets=np.linspace(-row['width_m']/2+.03,row['width_m']/2-.03,11)
    distances=np.linspace(.18,1.50,34)
    xy=np.array([q+x*a+s*n for x in offsets for s in distances])
    origin=np.array(json.loads((base/'manifest.json').read_bytes())['assembled_origin_east_up_south_m'])
    sc=trimesh.load_scene(base/'campus.glb',process=False)
    eyes=np.column_stack((xy[:,0],np.full(len(xy),row['grade']+.30),xy[:,1]))
    support=np.full(len(xy),-np.inf)
    obstacles=[]
    for node in sc.graph.nodes_geometry:
        tf,k=sc.graph[node]
        bounds=sc.geometry[k].bounds+tf[:3,3]+origin
        if np.any(bounds[1,[0,2]]<xy.min(axis=0)) or np.any(bounds[0,[0,2]]>xy.max(axis=0)):continue
        mesh=_world_mesh(sc,[node],origin)
        hits,ids,_=mesh.ray.intersects_location(eyes,np.tile([0,-1.,0],(len(xy),1)),multiple_hits=False)
        if len(ids):support[ids]=np.maximum(support[ids],hits[:,1])
        obstacles.append((node,mesh))
    if not np.isfinite(support).all():raise ValueError('Missing threshold surface')
    probes=np.concatenate([np.column_stack((xy[:,0],support+h,xy[:,1])) for h in (.35,1.1,1.65)])
    occupied={}
    for name,mesh in obstacles:
        ids=np.all((probes>=mesh.bounds[0])&(probes<=mesh.bounds[1]),axis=1)
        if ids.any():
            count=int(mesh.contains(probes[ids]).sum())
            if count:occupied[name]=count
    diff=abs(support-row['grade'])
    return dict(floor_samples=len(xy),body_samples=len(probes),occupied=occupied,max_sill_error_m=float(diff.max()),
                max_adjacent_m=float(abs(np.diff(support.reshape(len(offsets),-1),axis=1)).max()),
                beyond_15cm=int((diff>.15).sum()),bad_locations=[dict(offset_m=float(offsets[i//len(distances)]),
                wall_distance_m=float(distances[i%len(distances)]),height_m=float(support[i])) for i in np.flatnonzero(diff>.15)])


if __name__=='__main__':
    doors=json.loads(Path(sys.argv[2]).read_bytes())
    print(json.dumps({node:check(Path(sys.argv[1]),row) for node,row in doors.items() if row['status']=='eligible'},indent=2))
