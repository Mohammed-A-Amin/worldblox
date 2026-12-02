"""Evaluate actual facade first-hit depths and eave geometry on a common older-flight cohort."""
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh


def stats(errors):
    return dict(count=len(errors),mae_m=float(np.mean(errors)),p90_m=float(np.quantile(errors,.9)),
                within10cm=int((errors<=.1).sum()))


def main():
    packages=["campus-repeated-first-echo-rails","campus-art-bay-structure","campus-art-bay-windows","campus-art-bay-pooled","campus-art-bay-panels"]
    meta=json.loads(Path("build",packages[-1],"sources.json").read_bytes())
    row=meta["bay_backing"]["observations"][0]
    root=Path("build/wall-observability");key=row["edge"]
    edge=json.loads((root/"edges.json").read_bytes())["features"][key]
    axis,n,o=map(np.array,(edge["axis"],edge["outward"],edge["start"]))
    x,d,z,c,f,l=np.load(root/"evaluation_only_lidar.npz")[key].T
    clean=(c==6)|((c==1)&(f==1)&(l==1))
    usable=clean&(x>=2)&(x<=38)&(d>-.35)&(d<.65)&(z>=97.8)&(z<=110.9)
    for height in (102.25,103.42):usable &= abs(z-height)>.40
    roof=clean&(x>=2)&(x<=38)&(d>.25)&(d<2.1)&(abs(z-111.52)<.35)
    xy=o+x[:,None]*axis
    results={}
    for pkg in packages:
        path=Path("build",pkg)
        m=json.loads((path/"manifest.json").read_bytes())
        scene=trimesh.load_scene(path/"campus.glb",process=False)
        mesh=_world_mesh(scene,[n for n in scene.graph.nodes_geometry if "_"+edge["feature"]+"_" in n],
                         np.array(m["assembled_origin_east_up_south_m"]))
        starts=xy[usable]+3*n
        hits,idx,_=mesh.ray.intersects_location(np.c_[starts[:,0],z[usable],starts[:,1]],
                                                 np.tile([-n[0],0,-n[1]],(len(starts),1)),multiple_hits=False)
        if len(idx)!=len(starts): raise ValueError("Missed facade rays")
        err=np.abs((hits[:,[0,2]]-xy[usable][idx])@n-d[usable][idx])
        roof_xy=xy[roof]+d[roof,None]*n
        roof_error=trimesh.proximity.closest_point(mesh,np.c_[roof_xy[:,0],z[roof],roof_xy[:,1]])[1]
        results[pkg]=dict(wall=stats(err),higher_wall=stats(err[z[usable][idx]>105]),eave=stats(roof_error))
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
