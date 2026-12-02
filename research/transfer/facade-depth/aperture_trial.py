"""Test independently detected recesses in a complete campus assembly."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from apertures import paired_recesses
from trial import frame,grade,RoofAssembly,set_mesh


def run(base,out,feature,prefix,wall,low,high,period,shoulders=False,held_stage=None):
    m=json.loads((base/"manifest.json").read_bytes())
    primary,older=[np.load(f"{prefix}-{i}-{wall}.npz") for i in (0,1)]
    transform=frame(primary)@trimesh.transformations.translation_matrix(m["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    node,=[n for n in scene.graph.nodes_geometry if "_"+feature+"_" in n and n.endswith("_building")]
    t,g=scene.graph[node];original=scene.geometry[g];shell=original.copy()
    shell.apply_transform(transform@t);shell.merge_vertices()
    if held_stage is not None:
        held=np.floor(primary["z"]/period)==held_stage
        def subset(mask):
            return {k:primary[k][mask] if k in ("st","side","z","src","intensity") else primary[k] for k in primary.files}
        older,primary=subset(held),subset(~held)
    regions=paired_recesses(primary,low,high,period,shoulders,held_stage)
    if held_stage is not None:
        regions=[r for r in regions if int(np.floor(r["low"]/period))==held_stage]
    cutters=[]
    for r in regions:
        bounds=np.array([[r['left'],r['backing'],r['low']],[r['right'],shell.bounds[1,1]+1,r['high']]])
        cutters.append(trimesh.creation.box(bounds=bounds))
    candidate=trimesh.boolean.difference([shell,*cutters],engine="manifold") if cutters else shell.copy()
    assert candidate.is_volume
    candidate.apply_transform(np.linalg.inv(transform@t))
    candidate.visual.vertex_colors=original.visual.vertex_colors[cKDTree(original.vertices).query(candidate.vertices)[1]]
    raw=RoofAssembly((base/"campus.glb").read_bytes())
    if cutters:set_mesh(raw,node,candidate)
    out.mkdir(parents=True,exist_ok=True)
    raw.write(out/"campus.glb")
    scene=trimesh.load_scene(out/"campus.glb",process=False)
    fitted=scene.geometry[scene.graph[node][1]].copy();fitted.apply_transform(transform@t)
    old,new=[grade(mesh,older,low,high) for mesh in (shell,fitted)]
    use=np.isfinite(old)&np.isfinite(new)
    changed=use&(abs(new-old)>.01)
    report=dict(recesses=regions,faces=len(fitted.faces),older_common=int(use.sum()),older_affected=int(changed.sum()),
                whole_mae_m=[float(np.abs(y[use]).mean()) for y in (old,new)],
                affected_mae_m=[float(np.abs(y[changed]).mean()) for y in (old,new)] if changed.any() else [])
    (out/"grade.json").write_text(json.dumps(report,indent=2)+"\n")
    print(len(regions),{k:v for k,v in report.items() if k!="recesses"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","out"):p.add_argument(k,type=Path)
    for k in ("feature","prefix"):p.add_argument(k)
    p.add_argument("wall",type=int)
    for k in ("low","high","period"):p.add_argument(k,type=float)
    p.add_argument("--shoulders",action="store_true")
    p.add_argument("--held-stage",type=int)
    run(**vars(p.parse_args()))
