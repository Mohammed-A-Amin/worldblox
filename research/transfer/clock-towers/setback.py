"""Measure belfry wall setback relative to the aligned cornice and rebuild a paired control."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely.geometry import Polygon
import trimesh

import belfry
from worldblox import build
from worldblox.export import write_json

HERE=Path(__file__).resolve().parent

def measure():
    import corner_check as c
    from grade import photo_points
    align=json.loads((HERE/"cornice-alignment.json").read_text())["results"]["ledge_aligned"]["parameters"]
    cloud=photo_points(c.reg)
    shoulder=c.xyz[0,2]+align[2]
    rect=c.transform(c.xyz,align)[:,:2]
    reports=[]
    for a,b in zip(rect,np.roll(rect,-1,axis=0)):
        axis=(b-a)/np.linalg.norm(b-a)
        normal=np.array([-axis[1],axis[0]])
        mid=(a+b)/2
        if (rect.mean(axis=0)-mid)@normal<0:
            normal*=-1
        delta=cloud[:,:2]-mid
        across=delta@axis/np.linalg.norm(b-a)
        depth=delta@normal
        # Sample the masonry beyond the outer bays; avoid corner intersections.
        keep=((abs(across)>.33)&(abs(across)<.44)&(cloud[:,2]>shoulder-6)&
              (cloud[:,2]<shoulder-2)&(depth>-.8)&(depth<1.8))
        d=depth[keep]
        reports.append(dict(count=len(d),median=float(np.median(d)) if len(d) else None,
                            q25=float(np.quantile(d,.25)) if len(d) else None,q75=float(np.quantile(d,.75)) if len(d) else None))
    good=[row["median"] for row in reports if row["count"]>=10]
    if len(good)<2:
        raise ValueError("At least two walls need ten observations")
    width=min(np.linalg.norm(np.roll(rect,-1,axis=0)-rect,axis=1))
    result=dict(faces=reports,fraction=float(np.median(good)/width),width_m=float(width))
    write_json(HERE/"setback-measurement.json",result)
    print(result)


def generate(poly,tags,survey,*args,**kwargs):
    pieces,meta=belfry.trial.generate(poly,tags,survey,*args,**kwargs)
    if meta.get("clock_tower_profile",{}).get("role")!="shaft" or tags.get("bells")!="carillon":
        return pieces,meta
    width=meta["clock_tower_profile"]["shaft_width_m"]
    shoulder=meta["max_roof_elevation_m"]
    outer=Polygon(poly.exterior)
    trim=outer.buffer(.2).difference(outer.buffer(-fraction*width,join_style="mitre"))
    slab=trimesh.creation.extrude_polygon(trim,width*.95,engine="earcut")
    mat=np.array([[1,0,0,0],[0,0,1,shoulder-width*1.02],[0,1,0,0],[0,0,0,1]])
    slab.apply_transform(mat)
    cutters=[slab]
    if not solid:
        cutters.extend(belfry.arch_cutters(poly,width,shoulder,.055,.21))
    mesh=trimesh.boolean.difference([pieces[0][1],*cutters],engine="manifold")
    if not mesh.is_volume: raise ValueError("Setback produced invalid geometry")
    mesh.visual.face_colors=pieces[0][1].visual.face_colors[-1]
    pieces[0]=("building",mesh)
    meta["estimated_wall_setback_m"]=fraction*width
    return pieces,meta

if __name__=="__main__":
    import sys
    if "--measure" in sys.argv:
        measure()
    else:
        fraction=json.loads((HERE/"setback-measurement.json").read_text())["fraction"]
        solid="--solid" in sys.argv
        if solid: sys.argv.remove("--solid")
        with patch.object(build,"load_map",belfry.trial.load),patch.object(build,"build_building",generate):
            build.main()
