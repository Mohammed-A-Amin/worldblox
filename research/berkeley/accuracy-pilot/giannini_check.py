"""Project the pilot's attached openings into previously calibrated Giannini review views."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

from worldblox.grid import Grid

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"giannini-openings"))
from geometry import images, model
from grade import grade

FID="w24025042"
EXPECTED={
    "cameras.bin":"a67f2823fe53cd7f722ffaed17282d404a21764334644f5ddb147a15a902d0ee",
    "images.bin":"9fa4a6c987b64faacc33b158ed7de48e1f584f477a2685e083730e1c1ce4c2c5",
    "points3D.bin":"a514413a7a81891d833fa0cd3faab019d7354ebd41282d3c90a0d612b5554f44",
}


def read(path):
    return json.loads(path.read_text())


def mapping(site_grid):
    construction=read(HERE.parent/"giannini-views/construction.json")
    fit=read(HERE.parent/"giannini-views/toe-fit.json")
    rotation=(np.asarray(construction["local_axes"]).T @ np.asarray(construction["world_axes"])
              @ np.asarray(fit["world_refit_rotation"]))
    scale=construction["metric_scale"]*fit["world_refit_scale"]
    shift=np.asarray(construction["world_origin"]) @ np.asarray(fit["world_refit_rotation"])*fit["world_refit_scale"]
    shift=shift+np.asarray(fit["world_refit_translation"])
    campus=Grid()

    def to_capture(site_xyz):
        points=np.array(site_xyz,copy=True)
        lon,lat=site_grid.lonlat(points[:,0],points[:,2])
        points[:,0],points[:,2]=campus.project(lon,lat)
        return (points-shift) @ rotation.T / scale + np.asarray(construction["point_origin"])
    return to_capture


def rows(scene, origin, capture):
    for node in sorted(scene.graph.nodes_geometry):
        if not node.startswith(f"facade-{FID}-"):
            continue
        tf,key=scene.graph[node]
        mesh=scene.geometry[key]
        kit=key.removeprefix("Kit-")
        if kit=="Cornice":
            continue
        local=mesh.vertices
        # Select pane material vertices, or the main wood leaf for doors, on the actual installed mesh.
        tex=mesh.visual.uv
        u,v=(tex[:,0]*4).astype(int),((1-tex[:,1])*2).astype(int)
        atlas_index=u+4*v
        mask=np.isin(atlas_index,[2] if kit=="Entry" else [4,5])
        if not mask.any():
            continue
        lo,hi=local[mask].min(axis=0),local[mask].max(axis=0)
        face=np.asarray([[lo[0],lo[1],lo[2]],[hi[0],lo[1],lo[2]],
                         [hi[0],hi[1],lo[2]],[lo[0],hi[1],lo[2]]])
        yield dict(id=node,kind="door" if kit=="Entry" else "window",
                   pilot=capture(trimesh.transform_points(face,tf)+origin).tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site",type=Path)
    args=parser.parse_args()
    calibration=Path("build/giannini-views/colmap/sparse/0")
    for name,sha in EXPECTED.items():
        path=calibration/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError(f"Unexpected Giannini calibration {name}")
    manifest=read(args.site/"candidate-source/manifest.json")
    origin=np.array(manifest["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(args.site/"Measured scene.glb",process=False)
    openings=list(rows(scene,origin,mapping(Grid(manifest["bounds_wsen"]))))
    proposals=read(args.site/"recipe.json")
    tags_by_id={p["id"]:p for p in proposals["tag_only_placements"]}
    # Tag-only geometry is the same here when kits/placements match. Check the actual recipe.
    compared=set(p["id"] for p in proposals["placements"] if p["feature"]==FID)
    same=all(tags_by_id.get(x["id"])==x for x in proposals["placements"] if x["feature"]==FID)
    same=same and compared=={p["id"] for p in tags_by_id.values() if p["feature"]==FID}
    labels={**read(HERE.parent/"giannini-openings/audit-labels.json"),
            **read(HERE.parent/"giannini-openings/selection-labels.json")}
    cameras=images(model(),[204,240,251])
    result={str(i):grade(cam,labels[str(i)],openings,"pilot") for i,cam in cameras.items()}
    summary=dict(building="Giannini Hall",kind="previously registered regression check outside the frozen 24 groups",
        calibration="Pinned Nerfstudio camera solution, validated four-corner geographic fit",
        metric="one-to-one frame box IoU at least 0.5",same_as_tags_only=same,
        labels=sum(r["labels"] for r in result.values()), hits=sum(len(r["matches"]) for r in result.values()),
        frames=result)
    (args.site/"Giannini opening regression.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({k:v for k,v in summary.items() if k!="frames"},flush=True)


if __name__=="__main__":
    main()
