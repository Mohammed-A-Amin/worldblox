"""Check older flight elevation peaks and true 3D point distances to two exported shells."""
import json
import argparse
from pathlib import Path
import numpy as np
import trimesh
from scipy.signal import find_peaks
from trial import frame


def measure(base,trial,feature,older,low,high):
    data=np.load(older)
    points=np.column_stack([data[k] for k in ("st","side","z")])
    points=points[(points[:,2]>low)&(points[:,2]<high)]
    m=json.loads((base/"manifest.json").read_bytes())
    origin=m["assembled_origin_east_up_south_m"]
    d=[]
    for folder in (base,trial):
        scene=trimesh.load_scene(folder/"campus.glb",process=False)
        node,=[n for n in scene.graph.nodes_geometry if "_"+feature+"_" in n and n.endswith("_building")]
        t,g=scene.graph[node]
        mesh=scene.geometry[g].copy()
        mesh.apply_transform(frame(data)@trimesh.transformations.translation_matrix(origin)@t)
        d.append(np.concatenate([trimesh.proximity.closest_point(mesh,q)[1] for q in np.array_split(points,1+len(points)//200)]))
    d=np.array(d)
    bins=np.arange(low,high+.01,.1)
    peaks,_=find_peaks(np.histogram(points[:,2],bins)[0],prominence=10)
    result={"returns":len(points),"mean_3d_distance_m":d.mean(axis=1).tolist(),"older_peaks":[]}
    for i in peaks:
        height=bins[i]+.05
        near=abs(points[:,2]-height)<.20
        result["older_peaks"].append(dict(elevation_m=height,returns=int(near.sum()),
                                           mean_distance_m=d[:,near].mean(axis=1).tolist()))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","trial"):p.add_argument(k,type=Path)
    p.add_argument("feature")
    p.add_argument("older",type=Path)
    for k in ("low","high"):p.add_argument(k,type=float)
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
