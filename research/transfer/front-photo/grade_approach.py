"""Compare exported upward-facing surfaces below the entrance awnings to older profiles."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from worldblox.experiment import mesh_heights


def read_ground(base,xy,ceiling):
    manifest=json.loads((base/"manifest.json").read_bytes())
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    origin=manifest["assembled_origin_east_up_south_m"]
    values=np.full(len(xy),-np.inf)
    for node in scene.graph.nodes_geometry:
        transform,key=scene.graph[node]
        mesh=scene.geometry[key].copy()
        mesh.apply_transform(transform)
        mesh.apply_translation(origin)
        low, high=mesh.bounds[:,[0,2]]
        mask=np.all((xy>=low)&(xy<=high),axis=1)
        if mask.any():
            if mesh.bounds[0,1]>ceiling:
                continue
            if mesh.bounds[1,1]>ceiling:
                mesh=mesh.slice_plane([0,ceiling,0],[0,-1,0])
            if len(mesh.faces):
                values[mask]=np.fmax(values[mask],mesh_heights(mesh,xy[mask]))
    return values


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","candidate","strip","measurements","profiles","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    survey=json.loads(args.measurements.read_bytes())
    older=np.array(list(json.loads(args.profiles.read_bytes()).values())[1])
    older=older[abs(older[:,0])<3]
    strip=np.load(args.strip)
    xy=strip["a"]+(older[:,0,None]+survey["canopy_center_station_m"])*strip["d"]+older[:,1,None]*strip["v"]
    report={}
    values={name:read_ground(place,xy,survey["threshold_primary_m"]+.5)
            for name,place in (("before",args.base),("after",args.candidate))}
    common=np.isfinite(values["before"])&np.isfinite(values["after"])
    for label,mask in (("stairs",older[:,1]<10.125),("forecourt",older[:,1]>=10.125)):
        group=report[label]={"survey_cells":int(mask.sum()),"paired":int((mask&common).sum())}
        for name,height in values.items():
            errors=abs(height[mask&common]-older[mask&common,2])
            group[name]=dict(covered=int(np.isfinite(height[mask]).sum()),median_m=np.median(errors),
                             p90_m=np.quantile(errors,.9))
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(report)
