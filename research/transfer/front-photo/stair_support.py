"""Seat measured stair treads and sample the undersides of the delivered brick geometry."""
import json
from pathlib import Path

import numpy as np
import trimesh

from stair_transfer import read_heights
from worldblox.experiment import mesh_heights


def locations(part):
    low=part.bounds[0,1]
    corners=part.vertices[np.isclose(part.vertices[:,1],low)][:,[0,2]]
    center=corners.mean(axis=0)
    order=np.argsort(np.arctan2(corners[:,1]-center[1],corners[:,0]-center[0]))
    a,b,_,d=corners[order]
    return np.array([a+u*(b-a)+v*(d-a) for u in (.025,.25,.5,.75,.975)
                     for v in (.025,.25,.5,.75,.975)])


def seat(flight,ground,continuous=False):
    parts=sorted(flight.split(only_watertight=False),key=lambda part:part.bounds[1,1])
    for i,part in enumerate(parts):
        levels=mesh_heights(ground,locations(part))
        if not np.isfinite(levels).all():
            raise ValueError("Terrain does not cover a measured tread")
        bottom,top=part.bounds[:,1]
        lower_top=parts[max(i-1,0)].bounds[1,1]
        depth=min(bottom,levels.min()-.025,lower_top-.025)
        part.vertices[np.isclose(part.vertices[:,1],bottom),1]=depth
    if continuous:
        return continuous_flight(parts)
    return trimesh.util.concatenate(parts)


def continuous_flight(parts):
    """Extrude one stair section with shared edges across the full measured width."""
    from shapely.geometry import Polygon
    start=parts[0].bounds.mean(axis=0)[[0,2]]
    end=parts[-1].bounds.mean(axis=0)[[0,2]]
    direction=(end-start)/np.linalg.norm(end-start)
    lateral=direction[::-1]*[-1,1]
    stations=[(part.vertices[:,[0,2]]-start)@direction for part in parts]
    cuts=[stations[0].min(),*[(left.max()+right.min())/2 for left,right in zip(stations,stations[1:])],stations[-1].max()]
    upper=[]
    lower=[]
    for part,a,b in zip(parts,cuts,cuts[1:]):
        bottom,top=part.bounds[:,1]
        upper.extend([(a,top),(b,top)])
        lower.extend([(a,bottom),(b,bottom)])
    section=Polygon(upper+lower[::-1])
    width_coords=(parts[0].vertices[:,[0,2]]-start)@lateral
    body=trimesh.creation.extrude_polygon(section,height=np.ptp(width_coords))
    origin=start+lateral*width_coords.min()
    body.apply_transform([[direction[0],0,lateral[0],origin[0]],[0,1,0,0],
                          [direction[1],0,lateral[1],origin[1]],[0,0,0,1]])
    if not body.is_volume:
        raise ValueError("Continuous stair failed topology check")
    return body


def grade(base,generated,owner,feature):
    manifest=json.loads((base/"manifest.json").read_bytes())
    origin=manifest["assembled_origin_east_up_south_m"]
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    def world_mesh(node):
        t,k=scene.graph[node]
        m=scene.geometry[k].copy()
        m.apply_transform(t)
        m.apply_translation(origin)
        return m
    source=trimesh.load_scene(generated/"candidate-stairs.glb",process=False)
    steps=source.geometry[source.graph[feature][1]].split(only_watertight=False)
    host=world_mesh(owner)
    host.merge_vertices()
    points=np.concatenate([locations(s) for s in steps])
    terrain=read_heights(base,points,{"ground"})
    tops=mesh_heights(host,points)
    host.apply_transform(np.diag([1,-1,1,1]))
    bottoms=-mesh_heights(host,points)
    cover=read_heights(base,points,{"grass","asphalt","concrete","ground"})
    clearance=np.asarray(bottoms)-terrain
    top_error=np.asarray(tops)-np.repeat([s.bounds[1,1] for s in steps],25)
    if not np.isfinite(np.r_[clearance,top_error]).all():
        raise ValueError("Missing exported intersections")
    return dict(treads=len(steps),probes=len(points),air_over_1cm=int(sum(clearance>.01)),
                air_over_5cm=int(sum(clearance>.05)),max_air_m=max(0.,float(max(clearance))),
                max_tread_top_error_m=float(max(abs(top_error))),landscape_above_1cm=int(np.sum(cover>tops+.01)))


if __name__=="__main__":
    import sys
    result=grade(Path(sys.argv[1]),Path(sys.argv[2]),"r01_c03_brick_2","w224673580")
    print(json.dumps(result,indent=2))
