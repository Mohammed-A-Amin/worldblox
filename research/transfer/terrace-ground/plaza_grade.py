"""Measure the delivered brick-to-terrain spacing across the affected pedestrian plaza."""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
import trimesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights


def run(folders,out):
    m=json.loads((folders[0]/"manifest.json").read_bytes())
    g=Grid(m["bounds_wsen"]);_,sc,_=load_map(g,Path(".cache/osm"))
    area=next(f for f in sc.features if f.id=="w1110681856")
    center=np.array([620.3900352188267,306.5946438700434])
    x,z=np.meshgrid(np.arange(-5,5,.10),np.arange(-5,5,.10))
    xy=np.c_[x.ravel(),z.ravel()]+center
    xy=xy[(np.linalg.norm(xy-center,axis=1)<5)&shapely.intersects_xy(area.geometry,*xy.T)]
    stats={}
    for folder in folders:
        s=trimesh.load_scene(folder/"campus.glb",process=False)
        def height(name):
            t,k=s.graph[name];off=np.array(m["assembled_origin_east_up_south_m"])+t[:3,3]
            return mesh_heights(s.geometry[k],xy-off[[0,2]])+off[1]
        delta=height("r02_c04_brick_2")-height("r02_c04_ground")
        heights=delta[np.isfinite(delta)]
        stats[folder.name]=dict(mapped_probes=len(xy),paired=len(heights),spacing_range_m=[heights.min(),heights.max()],
                                over_5cm=int(sum(heights>.05)),buried=int(sum(heights<0)))
    out.write_text(json.dumps(stats,indent=2)+"\n");print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("folders",nargs="+",type=Path)
    run(**vars(p.parse_args()))
