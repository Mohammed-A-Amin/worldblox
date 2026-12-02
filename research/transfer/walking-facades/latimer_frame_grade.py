"""Compare exported facade geometry to older-flight returns at the rebuilt north wall."""
import json
from pathlib import Path

import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh


def main():
    base,after=[Path("build")/v for v in ("campus-photo-masonry","campus-latimer-north-supported")]
    meta=json.loads((after/"sources.json").read_bytes())["latimer_frame"]
    fit=meta["fit"];key=meta["edge"]
    root=Path("build/wall-observability")
    edge=json.loads((root/"edges.json").read_bytes())["features"][key]
    fid,=edge["members"]
    x,d,z,cl,f,l=np.load(root/"evaluation_only_lidar.npz")[key].T
    first,last=min(fit["measured_column_centers_m"]),max(fit["measured_column_centers_m"])
    half=fit["column_width_m"]/2
    mask=(x>first-half)&(x<last+half)&(z>fit["levels_m"][0])&(z<max(fit["cap_heights_m"]))&((cl==6)|((cl==1)&(f==1)&(l==1)))
    xy=edge["start"]+x[mask,None]*edge["axis"]+d[mask,None]*edge["outward"]
    points=np.c_[xy[:,0],z[mask],xy[:,1]]
    results={}
    for package in (base,after):
        sc=trimesh.load_scene(package/"campus.glb",process=False)
        origin=np.array(json.loads((package/"manifest.json").read_bytes())["assembled_origin_east_up_south_m"])
        host=_world_mesh(sc,[n for n in sc.graph.nodes_geometry if "_"+fid+"_" in n],origin)
        dist=trimesh.proximity.closest_point(host,points)[1]
        results[package.name]=dict(points=len(dist),mae_m=float(dist.mean()),median_m=float(np.median(dist)),
                                   p90_m=float(np.quantile(dist,.90)),within_10cm=int((dist<=.10).sum()))
        upper=dist[z[mask] >= fit["levels_m"][1]]
        results[package.name]["at_or_above_first_measured_beam"]=dict(points=len(upper),mae_m=float(upper.mean()),
                                                                      within_10cm=int((upper<=.10).sum()))
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
