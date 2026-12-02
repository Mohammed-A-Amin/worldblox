"""Test a tagged four-face clock tower with a separately mapped pyramidal crown."""
from unittest.mock import patch

import numpy as np
from shapely.geometry import Polygon
import trimesh

from worldblox import build
from worldblox.buildings import _meters

original = build.build_building
profiles = {}


def key(poly):
    return poly.normalize().wkb


def load(*args, **kwargs):
    buildings, scenery, meta = load_original(*args, **kwargs)
    profiles.clear()
    for _, shaft, tags in buildings:
        if not (tags.get("amenity") == "clock" and tags.get("faces") == "4" and tags.get("display") == "analog"
                and tags.get("tower:construction") == "freestanding" and len(shaft.interiors) == 1):
            continue
        rectangle = shaft.minimum_rotated_rectangle
        if Polygon(shaft.exterior).area < .97 * rectangle.area:
            continue
        width = min(np.linalg.norm(np.diff(rectangle.exterior.coords,axis=0),axis=1))
        height = _meters(tags.get("height"))
        if height is None or height < width * 4:
            continue
        inner = Polygon(shaft.interiors[0])
        for _, part, t in buildings:
            if part.equals(inner) and t.get("roof:shape") == "pyramidal" and part.equals(part.convex_hull):
                profiles[key(shaft)] = ("shaft",width,height,shaft,tags)
                profiles[key(part)] = ("crown",width,height,shaft,tags)
    return buildings,scenery,meta


def clock_mesh(poly,width,center_y):
    coords = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    solids = []
    for a,b in zip(coords,coords[1:]):
        axis=(b-a)/np.linalg.norm(b-a)
        normal=np.array([-axis[1],axis[0]])
        mid=(a+b)/2
        if np.dot(normal,mid-np.array(poly.centroid.coords[0]))<0:
            normal *= -1
        plane = np.eye(4)
        plane[:3,0]=[axis[0],0,axis[1]]
        plane[:3,1]=[0,1,0]
        plane[:3,2]=[normal[0],0,normal[1]]
        plane[:3,3]=[mid[0],center_y,mid[1]]
        r=width*.25
        def add(mesh,pos,color):
            mesh.apply_translation(pos)
            mesh.apply_transform(plane)
            mesh.visual.vertex_colors=[*color,255]
            solids.append(mesh)
        for radius,depth,color in [(r,.09,(73,72,66)),(r*.94,.15,(220,215,195))]:
            add(trimesh.creation.cylinder(radius=radius,height=.10,sections=48),(0,0,depth),color)
        for k in range(12):
            angle=k*np.pi/6
            mark=trimesh.creation.box([r*.045,r*.14,.035])
            mark.apply_transform(trimesh.transformations.rotation_matrix(-angle,[0,0,1]))
            add(mark,(r*.77*np.sin(angle),r*.77*np.cos(angle),.22),(64,61,54))
        for angle,length in [(np.pi/3,.68*r),(-np.pi/3,.48*r)]:
            hand=trimesh.creation.box([r*.055,length,.055])
            hand.apply_transform(trimesh.transformations.rotation_matrix(-angle,[0,0,1]))
            add(hand,(length/2*np.sin(angle),length/2*np.cos(angle),.26),(58,60,54))
    return trimesh.util.concatenate(solids)


def generate(poly,tags,survey,*args,**kwargs):
    pieces,meta=original(poly,tags,survey,*args,**kwargs)
    profile=profiles.get(key(poly))
    if not profile or meta["roof_method"]!="tag or height prior":
        return pieces,meta
    role,width,height,shaft,shaft_tags=profile
    mesh=pieces[0][1]
    datum=mesh.bounds[0,1]+.15
    if role=="crown":
        parent_pieces,_=original(shaft,shaft_tags,survey,*args,**kwargs)
        datum=parent_pieces[0][1].bounds[0,1]+.15
    tip=datum+height
    if role=="shaft":
        mesh.vertices[:len(mesh.vertices)//2,1]=tip-2.2*width
        pieces.append(("clock_faces",clock_mesh(poly,width,datum+.60*height)))
        meta["min_roof_elevation_m"]=meta["max_roof_elevation_m"]=tip-2.2*width
    else:
        ring=np.array(poly.exterior.coords[:-1])
        low=np.column_stack((ring[:,0],np.full(len(ring),tip-2.2*width-.3),ring[:,1]))
        high=low.copy()
        high[:,1]=tip-1.6*width
        vertices=np.vstack([low,high,[poly.centroid.x,tip,poly.centroid.y]])
        mesh=trimesh.convex.convex_hull(vertices)
        mesh.visual.face_colors=[167,159,143,255]
        pieces=[("building",mesh)]
        meta.update(min_roof_elevation_m=tip-1.6*width,max_roof_elevation_m=tip)
    meta["clock_tower_profile"]=dict(role=role,estimated=True,shaft_width_m=width,tagged_height_m=height)
    return pieces,meta


load_original=build.load_map
if __name__=="__main__":
    with patch.object(build,"load_map",load),patch.object(build,"build_building",generate):
        build.main()
