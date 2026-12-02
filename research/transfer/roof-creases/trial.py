"""Rebuild planar roof faces against explicit ridge and hip lines."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import shapely
from shapely.geometry import Polygon

from worldblox import build, buildings

original=build.build_building
allow_irregular=False


def facets(poly,tags):
    rect=np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    a,b,c,d=rect
    if np.linalg.norm(b-a)<np.linalg.norm(c-b):
        a,b,c,d=b,c,d,a
    shape=tags["roof:shape"]
    if shape=="gabled" and tags.get("roof:orientation")=="across":
        a,b,c,d=b,c,d,a
    length=np.linalg.norm(b-a)
    width=np.linalg.norm(d-a)
    mid_a,mid_b=(a+d)/2,(b+c)/2
    offset=0 if shape=="gabled" else width/2 if shape=="hipped" else length/2
    direction=(b-a)/length
    left,right=mid_a+offset*direction,mid_b-offset*direction
    regions=[[a,b,right,left],[d,left,right,c],[a,left,d],[b,c,right]]
    faces=[]
    for ring in regions:
        part=Polygon(ring)
        if part.area<1e-7:
            continue
        clip=shapely.intersection(part,poly,grid_size=1e-7)
        for triangle in shapely.get_parts(shapely.constrained_delaunay_triangles(clip)):
            v=np.asarray(triangle.exterior.coords)[:3]
            if np.linalg.det(v[1:]-v[0])>0:
                v=v[::-1]
            faces.append(v)
    xy,idx=np.unique(np.round(np.vstack(faces),7),axis=0,return_inverse=True)
    triangles=idx.reshape(-1,3)
    directed=triangles[:,[0,1,1,2,2,0]].reshape(-1,2)
    _,first,count=np.unique(np.sort(directed,axis=1),axis=0,return_index=True,return_counts=True)
    return xy,triangles,directed[first[count==1]]


def generate(poly,tags,survey,*args,**kwargs):
    pieces,meta=original(poly,tags,survey,*args,**kwargs)
    if (tags.get("roof:shape") not in {"gabled","pyramidal","hipped"} or not kwargs.get("complete_footprint",True)
            or meta["roof_method"]!="tag or height prior" or poly.interiors
            or (not allow_irregular and poly.area/poly.minimum_rotated_rectangle.area < .95)):
        return pieces,meta
    model=buildings.prepare_building(poly,tags,survey)
    xy,tri,edges=facets(poly,tags)
    top=buildings._fallback_top(poly,xy,tags,model.wall_ground,model.bottom,model.tag_height)
    mesh=buildings.shell(replace(model,xy=xy,faces=tri,boundary=edges),top)
    if not mesh.is_volume:
        raise ValueError("Non-volume ridge mesh")
    meta.update(roof_profile="explicit mapped roof crease",min_roof_elevation_m=float(top.min()),max_roof_elevation_m=float(top.max()))
    return [("building",mesh)],meta


if __name__=="__main__":
    import sys
    allow_irregular = "--irregular" in sys.argv
    if allow_irregular:
        sys.argv.remove("--irregular")
    with patch.object(build,"build_building",generate):
        build.main()
