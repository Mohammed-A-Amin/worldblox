"""Retain repeat detections corroborated in the older scan and attached to an exported facade."""
import json
import sys

from balcony_returns import fit
from pathlib import Path

import numpy as np
import trimesh

from opening_readback import readback
from package_ledges import run, mesh_heights, _world_mesh


def main(guards=False,first_echo=False):
    directory=Path(__file__).parent
    base=Path("build/campus-latimer-north-supported")
    out=Path("build/campus-repeated-balconies" if guards else "build/campus-repeated-projections")
    if first_echo:out=Path("build/campus-repeated-first-echo-rails")
    manifest=json.loads((base/"manifest.json").read_bytes())
    origin=np.array(manifest["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    edges=json.loads(Path("build/wall-observability/edges.json").read_bytes())["features"]
    terrain=_world_mesh(scene,[n for n in scene.graph.nodes_geometry if n.endswith("_ground")],origin)
    observations=[]; cameras=[]; audit=[]
    for row in json.loads((directory/"repeated-shelves.json").read_bytes()):
        edge=edges[row["edge"]];features=row["features"]
        a,n,o=map(np.array,(edge["axis"],edge["outward"],edge["start"]))
        probes=[dict(location=[x,f["height_m"]-.05]) for f in features
                for x in np.linspace(f["start_m"],f["end_m"],5)]
        depths=readback(base,edge,probes)
        stations=np.array([v["location"][0] for v in probes])
        floors=mesh_heights(terrain,o+a*stations[:,None]+.8*n)
        older=row["older"]
        valid=(np.count_nonzero(older["peaks"])>=3 and np.mean(older["peaks"])>=2*max(.5,np.mean(older["midpoints"]))
               and all(d is not None and abs(d)<.035 for d in depths)
               and np.isfinite(floors).all() and np.min(np.array([p["location"][1] for p in probes])-floors)>2)
        audit.append(dict(edge=row["edge"],wall_depths_m=depths,minimum_clearance_m=float(min(p["location"][1]-f for p,f in zip(probes,floors))),accepted=bool(valid)))
        if not valid:continue
        if guards:
            with np.load("build/wall-observability/primary_lidar.npz") as archive:
                data=archive[row["edge"]]
            for feature in features:
                guard=fit(data,feature,first_echo)
                if guard:
                    feature["guard"]=guard
                    feature["start_m"]=min(feature["start_m"],guard["left_m"]-.04)
                    feature["end_m"]=max(feature["end_m"],guard["right_m"]+.04)
                    feature["outward_m"]=max(feature["outward_m"],guard["front_m"]+.04)
        observations.append(row)
        center=np.median(stations);height=np.median([p["height_m"] for p in features])
        for along,distance in [(-8,10),(7,7)]:
            target=o+a*center
            eye=target+a*along+n*distance
            ground=mesh_heights(terrain,eye[None])[0]
            cameras.append(dict(eye=([eye[0],ground+1.65,eye[1]]-origin).tolist(),
                                target=([target[0],height-.65,target[1]]-origin).tolist()))
    (directory/"repeated-contact.json").write_text(json.dumps(audit,indent=2)+"\n")
    run(base,observations,out,False,transfer_views=cameras,trial_key="repeated_projections")


if __name__=="__main__":
    main("--guards" in sys.argv, "--first-echo" in sys.argv)
