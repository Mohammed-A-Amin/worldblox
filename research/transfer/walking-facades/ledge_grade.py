"""Compare nearest actual host/ledge triangles with the same older localized returns."""
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh


def grade(base,after,key=None):
    sources=json.loads((after/"sources.json").read_bytes())
    meta=sources[key] if key else sources.get("transferred_facade_ledges", sources["walking_facade_trial"])
    m=json.loads((base/"manifest.json").read_bytes());origin=np.array(m["assembled_origin_east_up_south_m"])
    scenes=[trimesh.load_scene(p/"campus.glb",process=False) for p in (base,after)]
    directory=Path("build/wall-observability");older=np.load(directory/"evaluation_only_lidar.npz")
    edges=json.loads((directory/"edges.json").read_bytes())["features"]
    rows=[]
    for obs in meta["observations"]:
        edge=edges[obs["edge"]];fid,=edge["members"]
        x,d,z,cls,first,last=older[obs["edge"]].T
        meshes=[_world_mesh(sc,[n for n in sc.graph.nodes_geometry if "_"+fid+"_" in n],origin) for sc in scenes]
        for feature in obs["features"]:
            h=feature["height_m"]
            mask=(x>=feature["start_m"])&(x<=feature["end_m"])&(d>=-.1)&(d<feature["outward_m"]+.30)&(abs(z-h)<.30)&((cls==6)|((cls==1)&(first==1)&(last==1)))
            xy=edge["start"]+x[mask,None]*edge["axis"]+d[mask,None]*edge["outward"]
            points=np.c_[xy[:,0],z[mask],xy[:,1]]
            scores=[]
            for mesh in meshes:
                distances=trimesh.proximity.closest_point(mesh,points)[1] if len(points) else []
                scores.append(dict(mae_m=float(np.mean(distances)) if len(points) else None,
                                   within10cm=int(np.sum(np.asarray(distances)<.10))))
            rows.append(dict(host=fid,start_m=feature["start_m"],height_m=h,older_returns=len(points),scores=scores))
    return rows


if __name__=="__main__":
    print(json.dumps(grade(*map(Path,sys.argv[1:])),indent=2))
