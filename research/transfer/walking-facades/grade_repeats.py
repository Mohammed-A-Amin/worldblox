"""Compare actual before/after meshes and a phase-shifted equal-triangle control."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh


def main(after):
    paths=[Path("build")/p for p in ("campus-latimer-north-supported",after)]
    sources=json.loads((paths[1]/"sources.json").read_bytes())
    row,=sources["repeated_projections"]["observations"]
    key=row["edge"];root=Path("build/wall-observability")
    edge=json.loads((root/"edges.json").read_bytes())["features"][key]
    origin=np.array(json.loads((paths[0]/"manifest.json").read_bytes())["assembled_origin_east_up_south_m"])
    a,n,o=map(np.array,(edge["axis"],edge["outward"],edge["start"]))
    fid,=edge["members"]
    heights=[f["height_m"] for f in row["features"]]
    stations=[(f["end_m"]+f["start_m"])/2 for f in row["features"]]
    x,d,z,c,f,l=np.load(root/"evaluation_only_lidar.npz")[key].T
    # Include both the occupied stations and the spaces between them. Use identical bounds for the phase control.
    usable=(x>0)&(x<edge["length_m"])&(d>-.3)&(d<2)&((c==6)|((c==1)&(f==1)&(l==1)))
    xy=o+x[:,None]*a+d[:,None]*n
    points=np.c_[xy[:,0],z,xy[:,1]]
    scenes=[trimesh.load_scene(p/"campus.glb",process=False) for p in paths]
    meshes=[_world_mesh(s,[node for node in s.graph.nodes_geometry if f"_{fid}_" in node],origin) for s in scenes]
    new,=[node for node in scenes[1].graph.nodes_geometry if node.endswith("_repeated_projections")]
    shifted=_world_mesh(scenes[1],[new],origin)
    delta=np.median(np.diff(stations))/2
    shifted.apply_translation([a[0]*delta,0,a[1]*delta])
    meshes.append(trimesh.util.concatenate([meshes[0],shifted]))
    results={}
    cohorts=[("feature_height",abs(z-np.median(heights))<.4),
             ("three_metre_neighborhood",abs(z-np.median(heights))<1.5)]
    guards=[f["guard"]["top_m"] for f in row["features"] if "guard" in f]
    if guards:
        cohorts.append(("rail_height_outward", (abs(z-np.median(guards))<.30)&(d>.45)))
        cohorts.append(("rail_height_outward_first_echo", (abs(z-np.median(guards))<.30)&(d>.45)))
    for label,mask in cohorts:
        valid=usable
        if label.endswith("first_echo"):
            valid=(x>0)&(x<edge["length_m"])&(d<2)&((c==6)|((c==1)&(f==1)))
        cohort=points[valid&mask]
        scores={}
        for version,mesh in zip(("base","added","half_pitch_shift"),meshes,strict=True):
            distances=trimesh.proximity.closest_point(mesh,cohort)[1]
            scores[version]=dict(mae_m=float(distances.mean()),within10cm=int((distances<=.10).sum()))
        results[label]=dict(count=len(cohort),scores=scores)
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "campus-repeated-projections")
