"""Candidate belfry grammar for an already identified freestanding carillon."""
from unittest.mock import patch

import numpy as np
from shapely.geometry import Polygon
import trimesh

import trial
from worldblox import build


def arch_cutters(poly, width, shoulder, radius_fraction=.105, pitch_fraction=.265):
    corners = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    center = np.array(poly.centroid.coords[0])
    # Opposing sides share the opening through the hollow shaft.
    for a,b in zip(corners[:2],corners[1:3]):
        axis=(b-a)/np.linalg.norm(b-a)
        normal=np.array([-axis[1],axis[0]])
        for bay in (-1,0,1):
            radius=width*radius_fraction
            bottom=shoulder-width*.97
            spring=shoulder-width*.18-radius
            arc=np.linspace(0,np.pi,17)
            arch=Polygon([(radius,bottom), *zip(radius*np.cos(arc),spring+radius*np.sin(arc)),(-radius,bottom)])
            cutter=trimesh.creation.extrude_polygon(arch,3*width)
            placement=np.eye(4)
            placement[:3,0]=[axis[0],0,axis[1]]
            placement[:3,2]=[normal[0],0,normal[1]]
            origin=center+axis*(bay*pitch_fraction*width)-1.5*width*normal
            placement[:3,3]=[origin[0],0,origin[1]]
            cutter.apply_transform(placement)
            yield cutter


def generate(poly,tags,survey,*args,**kwargs):
    pieces,meta=trial.generate(poly,tags,survey,*args,**kwargs)
    profile=meta.get("clock_tower_profile",{})
    if profile.get("role")!="shaft" or tags.get("bells")!="carillon":
        return pieces,meta
    mesh=pieces[0][1]
    cutters=list(arch_cutters(poly,profile["shaft_width_m"],meta["max_roof_elevation_m"]))
    carved=trimesh.boolean.difference([mesh,*cutters],engine="manifold")
    if not carved.is_volume:
        raise ValueError("Belfry subtraction produced an open shaft")
    carved.visual.face_colors=mesh.visual.face_colors[-1]
    pieces[0]=("building",carved)
    meta["belfry"]={"bays_per_side":3,"shape":"estimated semicircular arch"}
    return pieces,meta


if __name__=="__main__":
    with patch.object(build,"load_map",trial.load),patch.object(build,"build_building",generate):
        build.main()
