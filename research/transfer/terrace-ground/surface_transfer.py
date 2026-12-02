"""Grade the visible terrain and grass together at individual older ground returns."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from flight import read_ground
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid


def run(base,after,out):
    m=json.loads((after/"manifest.json").read_bytes());grid=Grid(m["bounds_wsen"])
    src=json.loads((after/"sources.json").read_bytes())["wall_terrain_transfer"]
    scenes=[trimesh.load_scene(folder/"campus.glb",process=False) for folder in (base,after)]
    stats=[];errors=[[],[]]
    for r in src["trial"]:
        node=r["tile"]+"_ground"
        if node not in src["patched_nodes"]:continue
        c=np.array(r["center"])
        points=read_ground(grid,(*c-5,*c+5),"USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")
        p=points[np.linalg.norm(points[:,:2]-c,axis=1)<=5]
        def heights(scene,name):
            pose,k=scene.graph[name]
            off=pose[:3,3]+m["assembled_origin_east_up_south_m"]
            return mesh_heights(scene.geometry[k],p[:,:2]-off[[0,2]])+off[1]
        result={}
        for j,scene in enumerate(scenes):
            grass=np.full(len(p),np.nan)
            for name in scene.graph.nodes_geometry:
                if name.startswith(r["tile"]+"_grass_"):grass=np.fmax(grass,heights(scene,name))
            land=heights(scene,node);visible=np.fmax(land,grass)
            residual=abs(visible-p[:,2]);errors[j].extend(residual)
            result[['before','after'][j]]=dict(mae_m=float(residual.mean()),grass_above_land_15cm=int((grass-land>.15).sum()))
        stats.append(dict(tile=r["tile"],points=len(p),**result))
    data=dict(sites=stats,pooled_mae_m=[float(np.mean(e)) for e in errors],pooled_p90_m=[float(np.quantile(e,.9)) for e in errors])
    out.write_text(json.dumps(data,indent=2)+"\n");print(data["pooled_mae_m"],data["pooled_p90_m"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','after','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
