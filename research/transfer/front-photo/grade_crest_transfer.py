"""Regrade all four Evans walls from the final assembly on the same fixed vertical window."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from crest_envelope import frame,score


def run(base,candidate,prefix,feature,out):
    shells=[]
    for folder in (base,candidate):
        m=json.loads((folder/"manifest.json").read_bytes())
        scene=trimesh.load_scene(folder/"campus.glb",process=False)
        host,=[n for n in scene.graph.nodes_geometry if "_"+feature+"_" in n and n.endswith("_building")]
        t,k=scene.graph[host]
        mesh=scene.geometry[k].copy()
        mesh.apply_transform(trimesh.transformations.translation_matrix(m["assembled_origin_east_up_south_m"])@t)
        shells.append(mesh)
    models=json.loads((candidate/"sources.json").read_bytes())["roof_edge_envelopes"]
    rows=[]
    for key,value in sorted(models.items()):
        fid,wall=key.split(":")
        if fid!=feature:
            continue
        data=np.load(f"{prefix}-1-{wall}.npz")
        meshes=[s.copy() for s in shells]
        for mesh in meshes:
            mesh.apply_transform(frame(data))
        model=dict(value["params"])
        model["lower"]=model["top"]-4.5
        rows.append(dict(wall=wall,**score(*meshes,data,model)))
    weights=[r["paired"] for r in rows]
    result=dict(walls=rows,paired_wall_samples=sum(weights),weighted_mae_m=np.average(
        [r["mae_m"] for r in rows],weights=weights,axis=0).tolist())
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("base","candidate","prefix","feature","out"):
        parser.add_argument(k,type=str if k=="feature" else Path)
    run(**vars(parser.parse_args()))
