"""Small street objects placed at mapped points, with inferred dimensions in metres."""

import math
import numpy as np
from shapely import Point
from shapely.ops import nearest_points

FACES=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
CORNERS=np.array([[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1],
                  [-1,1,-1],[1,1,-1],[1,1,1],[-1,1,1]],float)/2


def block(mesh,x,y,z,length,height,width,role,axis=(1,0)):
    q=CORNERS*[length,height,width]
    a,b=axis
    v=np.column_stack((x+a*q[:,0]-b*q[:,2],y+q[:,1],z+b*q[:,0]+a*q[:,2]))
    mesh.add("fixtures",v,FACES,role)


def door(mesh,point,ground,hosts):
    if not len(hosts.geometries):return False
    candidates=hosts.query(point.buffer(.8),predicate="intersects")
    best=None
    for i in candidates:
        ring=hosts.geometries[i].exterior
        dist=ring.distance(point)
        if dist>.8 or (best and dist>=best[0]):continue
        line=np.asarray(ring.coords)[:,:2]; direction=np.diff(line,axis=0)
        norm=(direction*direction).sum(axis=1); ok=norm>2
        rel=np.array(point.coords[0][:2])-line[:-1]
        t=np.clip((rel*direction).sum(axis=1)/np.maximum(norm,1e-12),0,1)
        feet=line[:-1]+t[:,None]*direction
        d=np.where(ok,np.linalg.norm(feet-np.array(point.coords[0][:2]),axis=1),np.inf)
        edge=int(np.argmin(d))
        if d[edge]>.8:continue
        best=(dist,feet[edge],direction[edge]/math.sqrt(norm[edge]))
    if best is None:return False
    _,p,axis=best; x,z=p; y=ground.at([p])[0]
    # Set the opening marker astride the mapped wall so it is visible on its exterior.
    block(mesh,x,y+1.1,z,1.15,2.2,.32,"display_glass_warm",axis)
    block(mesh,x,y+2.23,z,1.32,.13,.36,"cut_stone",axis)
    return True


def prop(mesh,point,t,ground,roads):
    x,z=point.coords[0][:2]; y=ground.at([[x,z]])[0]
    a=t.get("amenity"); h=t.get("highway"); barrier=t.get("barrier")
    if h=="crossing":
        if not len(roads.geometries):return False
        line=roads.geometries[roads.nearest(point)]
        if line.geom_type!="LineString" or line.distance(point)>8:return False
        d=line.project(point); p=line.interpolate(max(0,d-1)); q=line.interpolate(min(line.length,d+1))
        along=np.array(q.coords[0][:2])-p.coords[0][:2]; length=np.linalg.norm(along)
        if length<.1:return False
        along/=length; across=np.array([-along[1],along[0]])
        for off in np.linspace(-2.4,2.4,6):
            xx,zz=np.array([x,z])+off*across
            block(mesh,xx,ground.at([[xx,zz]])[0]+.34,zz,2.3,.04,.42,"stripe",along)
    elif h in {"street_lamp","traffic_signals","bus_stop"}:
        height={"street_lamp":6.3,"traffic_signals":3.6,"bus_stop":2.5}[h]
        block(mesh,x,y+height/2,z,.15,height,.15,"metal")
        block(mesh,x,y+height,z,.65,.45,.33,"walk" if h=="street_lamp" else "metal")
    elif a=="bench":
        block(mesh,x,y+.43,z,1.65,.16,.53,"cedar")
        for off in [-.58,.58]:block(mesh,x+off,y+.19,z,.12,.39,.39,"metal")
    elif a in {"waste_basket","drinking_water","bicycle_parking"} or barrier=="bollard":
        width=.18 if barrier else .45
        block(mesh,x,y+.45,z,width,.90,width,"metal")
    else:return False
    return True
