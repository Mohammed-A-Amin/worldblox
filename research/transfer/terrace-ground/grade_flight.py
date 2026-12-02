"""Evaluate each terrain variant at individual older-flight ground returns."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from flight import read_ground
from worldblox.grid import Grid
from worldblox.experiment import mesh_heights


def grade(base,contacts,candidates,out):
    m=json.loads((base/"manifest.json").read_bytes())
    ids=json.loads((candidates[0]/"grade.json").read_bytes())["ids"]
    centers=np.array([s["xy"] for s in json.loads(contacts.read_bytes()) if s["ids"][0] in ids])
    points=read_ground(Grid(m["bounds_wsen"]),(*centers.min(0)-8,*centers.max(0)+8),"USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")
    points=points[np.linalg.norm(points[:,None,:2]-centers,axis=-1).min(1)<7]
    s=trimesh.load_scene(base/"campus.glb",process=False)
    t,k=s.graph["r02_c09_ground"];off=t[:3,3]+m["assembled_origin_east_up_south_m"]
    def stats(mesh):
        diff=np.abs(mesh_heights(mesh,points[:,:2]-off[[0,2]])+off[1]-points[:,2])
        return dict(n=len(diff),mae=float(diff.mean()),p90=float(np.quantile(diff,.9)),median=float(np.median(diff)))
    result={"original":stats(s.geometry[k])}
    for d in candidates:
        model=trimesh.load_scene(d/"terrain.glb",process=False)
        result[d.name]=stats(next(iter(model.geometry.values())))
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("base","contacts","out"):p.add_argument(a,type=Path)
    p.add_argument("candidates",type=Path,nargs="+")
    grade(**vars(p.parse_args()))
