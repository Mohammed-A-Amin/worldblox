"""Test the existing ledge generator on each wall of a candidate exterior."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from bounded import cutters
from ledges import ledges
from trial import frame, grade


def run(base, feature, prefix, output, planes=False, horizontal=False,connect=False,require_flanks=False):
    meta=json.loads((base/"manifest.json").read_bytes())
    origin=np.array(meta["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    node,=[n for n in scene.graph.nodes_geometry if "_"+feature+"_" in n and n.endswith("_building")]
    transform,key=scene.graph[node]
    raw=scene.geometry[key]
    report={}
    for path in sorted(prefix.parent.glob(prefix.name+"-0-*.npz")):
        wall=path.stem.split("-")[-1]
        primary=np.load(path)
        older=np.load(prefix.with_name(prefix.name+"-1-"+wall+".npz"))
        shell=raw.copy()
        shell.apply_transform(frame(primary)@trimesh.transformations.translation_matrix(origin)@transform)
        solids,rows=([],[]) if horizontal else ledges(shell,primary)
        row=report[wall]=dict(ledges=rows,older_returns=len(older['z']))
        cuts=[]
        if horizontal:
            from horizontal_sections import sections
            shell.merge_vertices()
            solids=[]
            cuts,row["horizontal_sections"]=sections(shell,primary,require_flanks=require_flanks)
            if connect:
                from horizontal_sections import connect_sections
                fill,row["connections"]=connect_sections(shell,primary,row["horizontal_sections"])
                cuts.extend(fill)
        if planes:
            cuts,row["recesses"]=cutters(shell,primary,simplify=.20)
            outward,row["projections"]=cutters(shell,primary,outward=True,simplify=.20)
            solids.extend(outward)
        if not solids and not cuts:continue
        trial=trimesh.boolean.difference([shell,*cuts],engine="manifold") if cuts else shell
        if solids:trial=trimesh.boolean.union([trial,*solids],engine="manifold")
        distances=np.array([grade(mesh,older,*shell.bounds[:,2]) for mesh in (shell,trial)])
        valid=np.isfinite(distances).all(axis=0)
        changed=valid & (abs(distances[0]-distances[1])>.01)
        row.update(changed_rays=int(changed.sum()),finite_rays=int(valid.sum()),
                   changed_mae_m=np.abs(distances[:,changed]).mean(axis=1).tolist() if changed.any() else [])
    output.write_text(json.dumps(report,indent=2)+'\n')
    print({w:(len(r['ledges']),r.get('changed_rays'),r.get('changed_mae_m')) for w,r in report.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("feature")
    for k in ("prefix","output"):p.add_argument(k,type=Path)
    p.add_argument("--planes",action="store_true")
    p.add_argument("--require-flanks",action="store_true")
    p.add_argument("--connect",action="store_true")
    p.add_argument("--horizontal",action="store_true")
    run(**vars(p.parse_args()))
