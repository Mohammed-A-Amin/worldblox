"""Compare local depth evidence from both surveys at changed rays on a test frontage."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh
from bounded import cutters
from trial import frame,grade


def run(base,feature,prefix,wall,output):
    m=json.loads((base/"manifest.json").read_bytes())
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    name,=[n for n in scene.graph.nodes_geometry if "_"+feature+"_" in n and n.endswith("_building")]
    t,k=scene.graph[name]
    sources=[np.load(f"{prefix}-{i}-{wall}.npz") for i in range(2)]
    primary,older=sources
    shell=scene.geometry[k].copy()
    shell.apply_transform(frame(primary)@trimesh.transformations.translation_matrix(m["assembled_origin_east_up_south_m"])@t)
    low,high=shell.bounds[:,2]
    fits=[]
    for rectangular in (False,True):
        parts,_=cutters(shell,primary,outward=True,simplify=.20,rectangular=rectangular)
        fits.append(trimesh.boolean.union([shell,*parts],engine="manifold"))
    errors=np.array([grade(mesh,older,low,high) for mesh in fits])
    mask=(older['z']>=low)&(older['z']<=high)
    finite=np.isfinite(errors).all(axis=0)
    changed=finite&(abs(errors[0]-errors[1])>.01)
    index=cKDTree(np.c_[primary["st"],primary["z"]])
    result={}
    for label,keep in (("changed",changed),("unchanged",finite&~changed)):
        xy=np.c_[older["st"][mask][keep],older["z"][mask][keep]]
        neighborhoods=index.query_ball_point(xy,.25)
        differences=[]
        for target,ii in zip(older["side"][mask][keep],neighborhoods,strict=True):
            if len(ii)<3:continue
            differences.append(target-np.median(primary["side"][ii]))
        arr=np.asarray(differences)
        result[label]=dict(total=int(keep.sum()),matched=len(arr),radius_m=.25,
                           older_minus_primary_m=np.quantile(arr,[.1,.5,.9]).tolist() if len(arr) else [])
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path);parser.add_argument("feature");parser.add_argument("prefix",type=Path)
    parser.add_argument("wall",type=int);parser.add_argument("output",type=Path)
    run(**vars(parser.parse_args()))
