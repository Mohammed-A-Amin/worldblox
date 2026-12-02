"""Set a human-height camera inside the mapped plaza to resolve individual courses."""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
import trimesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights


def run(base,out):
    m=json.loads((base/"manifest.json").read_bytes())
    grid=Grid(m["bounds_wsen"]);_,sc,_=load_map(grid,Path(".cache/osm"))
    plaza=next(f.geometry for f in sc.features if f.id=="w1110681856")
    center=np.array(shapely.maximum_inscribed_circle(plaza,tolerance=.05).coords[0])
    tile=next(t.key for t in grid.tiles() if t.polygon.contains(shapely.Point(center)))
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    node,=[n for n in scene.graph.nodes_geometry if n.startswith(tile+"_brick_")]
    t,k=scene.graph[node];origin=np.array(m["assembled_origin_east_up_south_m"])
    xy=np.array([center,center+[1,1.8]])
    assert all(plaza.contains(shapely.Point(p)) for p in xy)
    y=mesh_heights(scene.geometry[k],xy-origin[[0,2]]-t[[0,2],3])+t[1,3]
    xz=xy-origin[[0,2]]
    cameras=json.loads((base/"cameras.json").read_bytes())[:1]
    cameras.append(dict(eye=[xz[0,0],y[0]+1.65,xz[0,1]],target=[xz[1,0],y[1],xz[1,1]]))
    (out/"cameras.json").write_text(json.dumps(cameras,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("base","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
