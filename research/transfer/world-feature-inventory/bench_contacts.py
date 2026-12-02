"""Read tile-split seat surfaces and assess the ground beneath both bench legs."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from shapely import Polygon, STRtree, union_all
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from waste_baskets import read_heights


def scan(folder):
    manifest=json.loads((folder/"manifest.json").read_bytes())
    origin=np.array(manifest["assembled_origin_east_up_south_m"])
    grid=Grid(manifest["bounds_wsen"])
    _,scenery,_=load_map(grid,Path(".cache/osm"))
    scene=trimesh.load_scene(folder/"campus.glb",process=False)
    polygons=[]
    heights=[]
    for node in scene.graph.nodes_geometry:
        if "_wood_" not in node:
            continue
        t,key=scene.graph[node]
        mesh=scene.geometry[key].copy()
        mesh.apply_transform(t)
        valid=(mesh.face_normals[:,1]>.99999)&(mesh.area_faces<.357)&(mesh.area_faces>1e-7)
        for tri in mesh.triangles[valid]+origin:
            polygons.append(Polygon(tri[:,[0,2]]))
            heights.append(float(tri[:,1].mean()))
    index=STRtree(polygons)
    seats={}
    for f in scenery.features:
        if f.kind!="bench" or not grid.polygon.covers(f.geometry):
            continue
        x,z=f.geometry.coords[0]
        try:
            angle=math.radians(float(f.tags.get("direction",0)))
        except ValueError:
            angle=0.
        along=np.array([math.cos(angle),math.sin(angle)])
        across=np.array([-along[1],along[0]])
        corners=[np.array([x,z])+a*.775*along+b*.23*across for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        footprint=Polygon(corners)
        levels=defaultdict(list)
        for i in index.query(footprint):
            if footprint.buffer(.001).covers(polygons[i]):
                levels[round(heights[i],3)].append(polygons[i])
        top=[h for h,parts in levels.items() if union_all(parts).area>.995*footprint.area]
        if len(top)!=1:
            continue
        key=(x,z,angle,top[0])
        if key in seats:
            seats[key]["ids"].append(f.id)
            continue
        probes=[]
        for side in (-1,1):
            center=np.array([x,z])+side*.53*along
            probes.append([center+a*.049*along+b*.169*across for a,b in [(-1,-1),(1,-1),(1,1),(-1,1),(0,0)]])
        seats[key]=dict(ids=[f.id],top=top[0],angle=angle,xy=[x,z],feet=np.array(probes).tolist())
    coords=np.array([s["feet"] for s in seats.values()])
    surface=read_heights(folder,coords.reshape(-1,2),{"ground","concrete","grass","pavers","brick","asphalt","gravel","stone"}).reshape(coords.shape[:-1])
    for seat,levels in zip(seats.values(),surface,strict=True):
        seat["gap_m"]=(seat["top"]-.51-levels).tolist()
    return list(seats.values())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    rows=scan(a.folder)
    a.out.write_text(json.dumps(rows,indent=2)+"\n")
    gaps=np.array([r["gap_m"] for r in rows])
    print(len(rows),"seats;",sum(len(r["ids"]) for r in rows),"records",np.nanpercentile(gaps,[0,10,50,90,100]),"gap >5cm legs",np.sum(gaps.min(axis=2)>.05))
