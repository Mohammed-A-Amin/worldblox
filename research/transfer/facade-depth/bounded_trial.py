"""Apply evidence-bounded wall planes and compare three exported meshes at identical references."""
import argparse
from pathlib import Path
import json
import shutil
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from trial import frame, grade, RoofAssembly, set_mesh
from bounded import cutters


def run(a):
    m=json.loads((a.base/"manifest.json").read_bytes())
    origin=m["assembled_origin_east_up_south_m"]
    primary,older=[np.load(f"{a.prefix}-{flight}-{a.wall}.npz") for flight in (0,1)]
    world=frame(primary)@trimesh.transformations.translation_matrix(origin)
    def host(folder):
        scene=trimesh.load_scene(folder/"campus.glb",process=False)
        node,=[n for n in scene.graph.nodes_geometry if "_"+a.feature+"_" in n and n.endswith("_building")]
        t,key=scene.graph[node]
        mesh=scene.geometry[key].copy()
        mesh.apply_transform(world@t)
        mesh.merge_vertices()
        return mesh,node,t,scene.geometry[key]
    shell,node,t,original=host(a.base)
    pieces,observations=cutters(shell,primary,simplify=a.simplify)
    additions,projections=cutters(shell,primary,outward=True,simplify=a.simplify,rectangular=a.rectangular,layered=a.layered) if a.projections else ([],[])
    section_rows=[]
    if a.horizontal:
        from horizontal_sections import sections
        section_pieces,section_rows=sections(shell,primary)
        pieces.extend(section_pieces)
    consensus=None
    if a.strip_consensus and a.projections and a.rectangular and any(r["rectangle"]["accepted"] for r in projections):
        from rectangle_transfer import spatial_votes,consistent
        stepped,stepped_rows=cutters(shell,primary,outward=True,simplify=a.simplify)
        alternatives=[trimesh.boolean.union([shell,*parts],engine="manifold") for parts in (stepped,additions)]
        low,high=shell.bounds[:,2]
        errors=np.array([grade(mesh,primary,low,high) for mesh in alternatives])
        changed=np.isfinite(errors).all(axis=0)&(abs(errors[0]-errors[1])>.01)
        inside=(primary["z"]>=low)&(primary["z"]<=high)
        votes=spatial_votes(primary,inside,errors,changed)
        consensus=dict(accepted=consistent(votes),votes=votes)
        if not consensus["accepted"]:
            additions,projections=stepped,stepped_rows
    ledge_rows=[]
    if a.ledges:
        from ledges import ledges
        extra,ledge_rows=ledges(shell,primary)
        additions.extend(extra)
    a.output.mkdir(exist_ok=True,parents=True)
    if pieces or additions:
        candidate=trimesh.boolean.difference([shell,*pieces],engine="manifold") if pieces else shell.copy()
        if additions:
            candidate=trimesh.boolean.union([candidate,*additions],engine="manifold")
        assert candidate.is_volume
        candidate.apply_transform(np.linalg.inv(world@t))
        candidate.visual.vertex_colors=original.visual.vertex_colors[cKDTree(original.vertices).query(candidate.vertices)[1]]
        raw=RoofAssembly((a.base/"campus.glb").read_bytes())
        set_mesh(raw,node,candidate)
        raw.write(a.output/"campus.glb")
    else:
        shutil.copyfile(a.base/"campus.glb",a.output/"campus.glb")
    fitted=host(a.output)[0]
    control=host(a.control)[0]
    errors=np.array([grade(s,older,*shell.bounds[:,2]) for s in (shell,control,fitted)])
    common=np.isfinite(errors).all(axis=0)
    heights=older["z"][(older["z"]>=shell.bounds[0,2])&(older["z"]<=shell.bounds[1,2])]
    report=dict(horizontal_sections=section_rows,layered=a.layered,rectangle_consensus=consensus,planes=observations,projections=projections,ledges=ledge_rows,faces=len(fitted.faces),older_total=len(heights),pieces=len(pieces),scores={})
    for name,mask in [("whole_wall",common),("below_old_cut",common&(heights<a.low)),("old_interval",common&(heights>=a.low)&(heights<=a.high)),("above_old_cut",common&(heights>a.high))]:
        report["scores"][name]=dict(count=int(mask.sum()),mae=np.abs(errors[:,mask]).mean(axis=1).tolist() if mask.any() else [])
    (a.output/"grade.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["scores"])
    cams=json.loads((a.control/"cameras.json").read_bytes())
    (a.output/"cameras.json").write_text(json.dumps([cams[a.camera]]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","control","output"):p.add_argument(k,type=Path)
    for k in ("feature","prefix"):p.add_argument(k)
    p.add_argument("wall",type=int)
    for k in ("low","high"):p.add_argument(k,type=float)
    p.add_argument("--camera",type=int,default=0)
    p.add_argument("--projections",action="store_true")
    p.add_argument("--simplify",type=float,default=0)
    p.add_argument("--horizontal",action="store_true")
    p.add_argument("--layered",action="store_true")
    p.add_argument("--strip-consensus",action="store_true")
    p.add_argument("--rectangular",action="store_true")
    p.add_argument("--ledges",action="store_true")
    run(p.parse_args())
