"""Locate two V19 contacts and survey the missing plaza edge in cross section."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from shapely import LineString, Point
from shapely.ops import substring

HERE=Path(__file__).resolve().parent
DETAIL=HERE.parents[1]
BASE=DETAIL/"ground-photo-campus-v19-verified"
WEST=HERE.parent/"chemistry-east-v18"
SOURCES=HERE.parent/"60"
sys.path.insert(0,str(WEST))
from screen import geometry, create_mesh
from chemistry_plaza_controls import FLIGHTS,scene_map
from benchmark_native import load_place,once,geometry_columns,children_by_name
from worldblox.experiment import mesh_heights

TILE="r01_c06"
ORIGIN=np.array([783.0683062573597,57.,405.1282866519269])
SCALE=.28
DONOR="r02_c06_chemistry_v17_elevated_paving"


def route_data():
    _,_,paths=scene_map()
    primary=LineString(paths[128463528])
    link=LineString(paths[430889522])
    joint=primary.project(Point(link.coords[0]))
    first=substring(link,3.35,0.)
    last=substring(primary,joint,115.7)
    route=LineString([*first.coords,*list(last.coords)[1:]])
    return route,joint


def lateral(route,position):
    a=route.interpolate(max(0,position-.06))
    b=route.interpolate(min(route.length,position+.06))
    jump=np.asarray(b.coords[0])-a.coords[0]
    jump=jump/np.linalg.norm(jump)
    return np.asarray(route.interpolate(position).coords[0]),np.array([-jump[1],jump[0]])


def probes(route,step=.10,lanes=(-.64,-.32,0.,.32,.64)):
    scale=np.linspace(0,route.length,int(route.length/step)+1)
    return scale,np.array([[p+d*rail for p,rail in (lateral(route,s) for s in scale)] for d in lanes])


def original_floors(parts,box):
    floor_rows={k:v for k,v in parts.items() if "building" not in k and
                (k.endswith("_ground") or any("_"+a+"_" in k for a in ("concrete","asphalt","pavers","stone","brick","wood","gravel","chemistry_v17")))}
    lo,hi=np.array(box.bounds).reshape(2,2)
    clips={}
    for n,tri in floor_rows.items():
        ends=tri[:,:,[0,2]]
        ok=((ends.min(axis=1)<=hi)&(ends.max(axis=1)>=lo)).all(axis=1)
        if ok.any():
            clips[n]=tri[ok]
    return create_mesh(np.concatenate(list(clips.values()))),create_mesh(parts[DONOR])


def read_surveys():
    return [np.load(SOURCES/f"{name}-chemistry-plaza.npz")["poly"][:,:3] for name in FLIGHTS]


def main():
    route,j=route_data()
    old,west=original_floors(geometry(once(BASE)),route.buffer(4))
    # First and second record are independently flown and registered.
    trees=[cKDTree(a[:,:2]) for a in read_surveys()]
    scale,xy=probes(route,1.0,(-1.25,-.9,-.55,0.,.55,.9,1.25))
    elevations=[mesh_heights(mesh,xy.reshape(-1,2)).reshape(xy.shape[:2]) for mesh in (old,west)]
    clouds=read_surveys()
    data={}
    for i,s in enumerate(scale):
        rec=[]
        for t,row in enumerate(xy[:,i]):
            mode=[]
            for t2,tree in enumerate(trees):
                support=clouds[t2][tree.query_ball_point(row,.30 if t2==0 else .50),2]
                support=support[(support>=106.4)&(support<=106.82)]
                mode.append([len(support),round(float(np.median(support)),3)] if len(support) else [])
            rec.append([round(float(elevations[0][t,i]),3),round(float(elevations[1][t,i]),3),*mode])
        data[round(float(s),3)]=rec
    print("route",route.length,j,list(route.coords))
    for p,row in data.items():
        print(p,row)
    (HERE/"profile.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()
