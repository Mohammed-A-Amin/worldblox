"""Grade actual exported portal mouths against reserved Giannini camera 225."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from shapely import Polygon
import trimesh

from giannini_check import EXPECTED, images, mapping, model, rows
from geometry import project
from realism_study import ARMS, read, world_mesh
from worldblox.export import write_json
from worldblox.grid import Grid


def overlap(a,b):
    if not (a.is_valid and b.is_valid):
        return 0.
    return a.intersection(b).area/max(1e-12,a.union(b).area)


def reference(manifest, mouth_boundaries):
    calibration=Path("build/giannini-views/colmap/sparse/0")
    for name,expected in EXPECTED.items():
        if hashlib.sha256((calibration/name).read_bytes()).hexdigest()!=expected:
            raise ValueError("Giannini camera calibration changed")
    held=read(Path(__file__).resolve().parents[1]/"giannini-portal/independent-225.json")
    camera=images(model(),[225])[225]
    frame=mapping(Grid(manifest["bounds_wsen"]))
    origin=np.asarray(manifest["assembled_origin_east_up_south_m"])
    scale=np.asarray(held["dimensions_px"])/[1000,665]
    landmarks=held["landmarks"]
    truth={name:Polygon([item["mouth"][key]["xy"] for key in ("TL","TR","BR","BL")])
           for name,item in landmarks.items() if name in mouth_boundaries}
    return camera, frame, origin, scale, truth


def score_mouths(scene, mouths, reference_camera):
    camera, frame, origin, scale, truth = reference_camera
    stone=world_mesh(scene,"fitted-portal-stone")
    tree=cKDTree(stone.vertices)
    scores={}
    for name,points in mouths.items():
        distances,ids=tree.query(points)
        if max(distances)>1e-4:
            raise ValueError("The graded aperture boundary is absent from the reloaded mesh")
        uv,z=project(camera,frame(stone.vertices[ids]+origin))
        if (z<=0).any():
            raise ValueError("The held-out camera cannot see the portal")
        scores[name]=dict(iou=overlap(Polygon(uv*scale),truth[name]),
                          exported_vertex_error_m=float(max(distances)))
    return scores


def grade(root,manifest_path):
    report=read(root/"results.json")
    ref=reference(read(manifest_path),report["portal_mouths"])
    camera,frame,origin,scale,truth=ref
    outcomes={}
    for arm in ARMS:
        scene=trimesh.load_scene(root/arm/"Measured scene.glb",process=False)
        if arm in {"Geometry","Both"}:
            scores=score_mouths(scene,report["portal_mouths"],ref)
        else:
            candidates=[]
            for item in rows(scene,origin,frame):
                uv,z=project(camera,np.asarray(item["pilot"]))
                if (z>0).all() and np.isfinite(uv).all():
                    candidates.append((item["kind"],Polygon(uv*scale)))
            options=[]
            for name, polygon in truth.items():
                kind="door" if name=="door" else "window"
                ranked=sorted(((overlap(polygon,q),i) for i,(k,q) in enumerate(candidates) if kind==k),
                              reverse=True)[:3]
                options.append(ranked+[(0.,-1)])
            possible=(items for items in itertools.product(*options)
                      if len({i for _,i in items if i>=0})==sum(i>=0 for _,i in items))
            chosen=max(possible,key=lambda items:sum(v for v,_ in items))
            scores={name:dict(iou=value) for name,(value,index) in zip(truth,chosen,strict=True)}
        outcomes[arm]=dict(eligible=len(scores),matches=sum(v["iou"]>=.5 for v in scores.values()),openings=scores,
                           representation="exported aperture mouth" if arm in {"Geometry","Both"}
                           else "exported door leaf and glazing proxies")
    result=dict(camera="independently labeled same-acquisition frame 225",
                metric="one-to-one polygon IoU; threshold 0.5",arms=outcomes,
                scope="one assisted public entry; comparison shows integration of local measured data")
    write_json(root/"registered-openings.json",result)
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site",type=Path)
    parser.add_argument("--manifest",required=True,type=Path)
    args=parser.parse_args()
    grade(args.site,args.manifest)
