"""Fit aperture width and repeat distance on two development views."""
import json
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import trimesh
import belfry
import corner_check as checks
from worldblox.export import write_json

HERE=Path(__file__).resolve().parent
SRC=Path("build/berkeley-clock-tower-shared")
FIT=HERE/"bay-width-fit.json"
params=json.loads((HERE/"cornice-alignment.json").read_text())["results"]["ledge_aligned"]["parameters"]
# The building origin used by the original generator includes the mapped inner hole.
from worldblox.grid import Grid
from worldblox.mapdata import load_map
shaft=next(poly for fid,poly,t in load_map(Grid(),Path(".cache/osm"))[0] if fid=="w24024507.0")
meta=checks.shaft
width=meta["clock_tower_profile"]["shaft_width_m"]
shoulder=meta["max_roof_elevation_m"]

def source_meshes():
    manifest=json.loads((SRC/"manifest.json").read_bytes())
    scene=trimesh.load(SRC/"campus.glb",process=False)
    solids=[]
    for name in scene.graph.nodes_geometry:
        if "_w1013163515_" not in name and "_w24024507." not in name:
            continue
        transform,key=scene.graph[name]
        mesh=scene.geometry[key].copy()
        mesh.apply_transform(transform)
        mesh.apply_translation(manifest["assembled_origin_east_up_south_m"])
        if "_w24024507." in name and name.endswith("_building"):
            shell=mesh
            shell.merge_vertices(merge_norm=True,merge_tex=True)
        else:
            solids.append(mesh)
    return shell,solids

def fit():
    shell,other=source_meshes()
    rows=[]
    # Original first and then nearest parameters first for deterministic ties.
    variants=sorted(((r,p) for r in (.055,.075,.09,.105) for p in (.18,.21,.235,.265)
                      if 2*r < p), key=lambda rp:abs(rp[0]-.105)+abs(rp[1]-.265))
    for r,p in variants:
        cutters=list(belfry.arch_cutters(shaft,width,shoulder,r,p))
        carved=trimesh.boolean.difference([shell,*cutters],engine="manifold")
        mesh=trimesh.util.concatenate([carved,*other])
        scores=checks.pixel_test(params,mesh,frame_ids=(100,190))
        positives=sum(v["opening"]["opened"] for v in scores.values())
        false=sum(v["solid"]["opened"] for v in scores.values())
        rows.append(dict(radius=r,pitch=p,opening_hits=positives,false_openings=false,score=positives-false))
    best=max(rows,key=lambda x:x["score"])
    write_json(FIT,dict(training=[100,190],trials=rows,selected=best))
    print(best)

if __name__=="__main__":
    if "--fit" in sys.argv:
        fit()
    else:
        best=json.loads(FIT.read_text())["selected"]
        original=belfry.arch_cutters
        def fitted(poly,w,h):
            return original(poly,w,h,best["radius"],best["pitch"])
        with patch.object(belfry,"arch_cutters",fitted),patch.object(belfry.build,"load_map",belfry.trial.load),patch.object(belfry.build,"build_building",belfry.generate):
            belfry.build.main()
