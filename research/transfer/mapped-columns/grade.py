"""Grade the assembled columns on an older LiDAR acquisition and compare a footprint prism."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from columns import outlines, extract
from worldblox.grid import Grid
from worldblox.campus_building_grade import _world_mesh
from worldblox.survey import prepare_survey


def metrics(mesh, xyz):
    _,dist,_=mesh.nearest.on_surface(xyz)
    return dict(count=len(dist), mean_m=float(np.mean(dist)), p90_m=float(np.quantile(dist,.90)))


def grade(before, after):
    meta=json.loads((after/"manifest.json").read_bytes())
    grid=Grid(meta["bounds_wsen"])
    source=json.loads((after/"sources.json").read_bytes())
    origin=np.array(meta["assembled_origin_east_up_south_m"])
    survey=prepare_survey(grid,Path(".cache/worldblox"),source="alameda")
    ref=survey.provenance["evaluation_only_lidar"]["dataset"]
    scenes=[trimesh.load_scene(p/"campus.glb",process=False) for p in (before,after)]
    names=[n for n in scenes[1].graph.nodes_geometry if "_stone_column_" in n]
    assert names and not any("_stone_column_" in n for n in scenes[0].graph.nodes_geometry)
    columns=_world_mesh(scenes[1],names,origin)
    records=[]
    centers=[]
    for fid,poly in outlines(grid,source["map"]["responses_sha256"]):
        center=np.asarray(poly.centroid.coords[0])
        components=[part for part in columns.split() if np.linalg.norm(part.centroid[[0,2]]-center)<1]
        if not components:
            continue
        mesh,=components
        floor,top=mesh.bounds[:,1]
        reference=extract(grid,poly.buffer(.2),ref,classes=(0,1,6))
        xyz=reference[:,[0,2,1]]
        xyz=xyz[xyz[:,1]>floor+1]
        shaft=xyz[xyz[:,1]<top-1]
        base=trimesh.creation.extrude_polygon(poly,top-floor)
        base.vertices=base.vertices[:,[0,2,1]]+[0,floor,0]
        centers.append([*center,floor])
        records.append(dict(way=fid,height_above_buried_base_m=top-floor,
                            profile_all=metrics(mesh,xyz),prism_all=metrics(base,xyz),
                            profile_shaft=metrics(mesh,shaft) if len(shaft) else None,
                            prism_shaft=metrics(base,shaft) if len(shaft) else None))
    c=np.mean(centers,axis=0)
    cam=np.array([c[0]+3,c[2]+1.75,c[1]-11])-origin
    target=np.array([c[0],c[2]+3.2,c[1]])-origin
    overview=np.array([c[0]+1.5,c[2]+1.75,c[1]-16])-origin
    (after/"cameras.json").write_text(json.dumps([dict(eye=eye.tolist(),target=target.tolist()) for eye in (cam,overview)])+"\n")
    return dict(assembly=meta["assembly_sha256"],reference=ref,components=len(columns.split()),records=records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("before","after","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(grade(a.before,a.after),indent=2)+"\n")
