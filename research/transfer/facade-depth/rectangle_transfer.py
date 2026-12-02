"""Compare primary-only rectangle proposals with their original stepped footprints."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from bounded import cutters
from trial import frame,grade


def spatial_votes(source,in_shell,errors,changed):
    votes={}
    for strip in np.unique(source["src"][in_shell][changed]):
        selection=changed&(source["src"][in_shell]==strip)
        xy=np.column_stack((source["st"][in_shell][selection],source["z"][in_shell][selection]))
        blocks,idx=np.unique(np.floor(xy/2).astype(int),axis=0,return_inverse=True)
        improvement=abs(errors[0,selection])-abs(errors[1,selection])
        gains=np.array([np.median(improvement[idx==i]) for i in range(len(blocks))])
        votes[int(strip)]=dict(blocks=len(blocks),median_gain_m=float(np.median(gains)),
                               fraction_improved=float(np.mean(gains>0)))
    return votes


def consistent(votes):
    supported=[v for v in votes.values() if v["blocks"]>=3]
    return len(supported)>=2 and all(v["median_gain_m"]>0 for v in supported)


def compare(base,feature,prefix,output,layered=False):
    manifest=json.loads((base/"manifest.json").read_bytes())
    origin=trimesh.transformations.translation_matrix(manifest["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    results={}
    nodes=[n for n in scene.graph.nodes_geometry if "_"+feature+"_" in n and n.endswith("_building")]
    if len(nodes)!=1:raise ValueError(f"{feature}: expected one shell, found {len(nodes)}")
    t,key=scene.graph[nodes[0]]
    for path in sorted(prefix.parent.glob(prefix.name+"-0-*.npz")):
        wall=path.stem.rsplit("-",1)[1]
        data=np.load(path)
        shell=scene.geometry[key].copy()
        shell.apply_transform(frame(data)@origin@t)
        modified,rows=cutters(shell,data,outward=True,simplify=.20,rectangular=True)
        result=results[wall]={"projections":rows}
        if not any(r["rectangle"]["accepted"] for r in rows):continue
        stepped,_=cutters(shell,data,outward=True,simplify=.20)
        candidates=[trimesh.boolean.union([shell,*pieces],engine="manifold") for pieces in (stepped,modified)]
        if layered:
            parts,layer_rows=cutters(shell,data,outward=True,simplify=.20,rectangular=True,layered=True)
            candidates.append(trimesh.boolean.union([shell,*parts],engine="manifold") if parts else shell)
            result["layered_regions"]=layer_rows
        evaluations={}
        for flight in (0,1):
            source=np.load(prefix.with_name(f"{prefix.name}-{flight}-{wall}.npz"))
            errors=np.array([grade(mesh,source,*shell.bounds[:,2]) for mesh in candidates])
            common=np.isfinite(errors).all(axis=0)
            changed=common&(np.ptp(errors,axis=0)>.01)
            h=source["z"];in_shell=(h>=shell.bounds[0,2])&(h<=shell.bounds[1,2])
            counts=np.unique(source["src"][in_shell][changed],return_counts=True)
            votes=spatial_votes(source,in_shell,errors,changed)
            evaluations[flight]=dict(spatial_votes=votes,common=int(common.sum()),changed=int(changed.sum()),
                changes_by_strip={int(k):int(v) for k,v in zip(*counts)},
                changed_mae_m=abs(errors[:,changed]).mean(axis=1).tolist() if changed.any() else [])
        result.update(primary_consensus=consistent(evaluations[0]["spatial_votes"]),evaluations=evaluations,faces=[len(m.faces) for m in candidates])
    output.write_text(json.dumps(results,indent=2)+'\n')


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path);p.add_argument("feature")
    for k in ("prefix","output"):p.add_argument(k,type=Path)
    p.add_argument("--layered",action="store_true")
    compare(**vars(p.parse_args()))
