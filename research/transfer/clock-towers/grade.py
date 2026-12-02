"""Compare the outside of the assembled tower to airborne returns at the same height."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

sys.path.insert(0,str(Path("research/berkeley/campanile-views").resolve()))
from grade import footprint, ground_z, independent
from worldblox.export import write_json

before=Path("build/berkeley-passage-standard-final")
parser=argparse.ArgumentParser()
parser.add_argument("--after",type=Path,default=Path("build/berkeley-clock-tower"))
parser.add_argument("--report",type=Path,default=Path(__file__).with_name("results.json"))
args=parser.parse_args()
after=args.after
poly,_=footprint()
ground,_=ground_z(poly)
points,_=independent(poly.buffer(2))
points=points[points[:,2]>=ground+25]
center=np.array([poly.centroid.x,-poly.centroid.y])
def load(folder):
    origin=np.array(json.loads((folder/"manifest.json").read_bytes())["assembled_origin_east_up_south_m"])
    scene=trimesh.load(folder/"campus.glb",process=False)
    parts=[]
    for n in scene.graph.nodes_geometry:
        if not any(k in n for k in ("_w1013163515_", "_w24024507.")):
            continue
        transform,k=scene.graph[n]
        m=scene.geometry[k].copy()
        m.apply_transform(transform)
        m.apply_translation(origin)
        parts.append(m)
    return trimesh.util.concatenate(parts),origin

def evaluate(folder):
    mesh,origin=load(folder)
    local_ground=mesh.bounds[0,1]+.15
    y=local_ground+points[:,2]-ground
    horizontal=points[:,[0,1]]*[1,-1]-center
    radius=np.linalg.norm(horizontal,axis=1)
    unit=horizontal/radius[:,None]
    start=center+unit*25
    ray=np.column_stack((-unit[:,0],np.zeros(len(y)),-unit[:,1]))
    hits,ids,_=mesh.ray.intersects_location(np.column_stack((start[:,0],y,start[:,1])),ray,multiple_hits=False)
    error=np.full(len(y),np.nan)
    error[ids]=np.abs(np.sum((hits[:,[0,2]]-center)*unit[ids],axis=1)-radius[ids])
    rows={}
    for low,high in [(25,55),(55,75),(75,100),(25,100)]:
        block=error[(points[:,2]-ground>=low)&(points[:,2]-ground<high)]
        good=np.isfinite(block)
        rows[f"{low}-{high}"]=dict(total=len(block),hits=int(good.sum()),within_1m=int((block<=1).sum()),
                                   median_m=float(np.nanmedian(block)),p90_m=float(np.nanquantile(block,.9)))
    return rows,origin,local_ground

a,_,_=evaluate(before)
b,o,g=evaluate(after)
print(a,b)
write_json(args.report,dict(before=a,after=b,clock_diameter_reference_m=17*.3048))
eye=np.array([center[0]-95,g+1.65,center[1]+35])-o
target=np.array([center[0],g+72,center[1]])-o
write_json(after/"cameras.json",[dict(name="tower from west",eye=eye.tolist(),target=target.tolist())])
