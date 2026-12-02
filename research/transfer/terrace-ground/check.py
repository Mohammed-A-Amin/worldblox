"""Compare serialized terrain under mapped circulation and the two relocated benches."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights
from worldblox.survey import prepare_survey


def run(before,after,contacts):
    m=json.loads((after/"manifest.json").read_bytes())
    grade=json.loads((after/"terrace-grade.json").read_bytes())
    seats=[r for r in json.loads(contacts.read_bytes()) if r["ids"][0] in grade["ids"]]
    centers=np.array([s["xy"] for s in seats])
    grid=Grid(m["bounds_wsen"])
    _,sc,_=load_map(grid,Path(".cache/osm"))
    survey=prepare_survey(grid,Path(".cache/worldblox"))
    lo=centers.min(0)-12;hi=centers.max(0)+12
    x,z=np.meshgrid(np.arange(lo[0],hi[0],.25),np.arange(lo[1],hi[1],.25))
    area=np.c_[x.ravel(),z.ravel()]
    walking=shapely.union_all([f.geometry for f in sc.features if f.kind in {"road","steps","bridge"} and f.geometry.intersects(shapely.box(*lo,*hi))])
    paths=area[shapely.intersects_xy(walking,*area.T)]
    feet=np.array([s["feet"] for s in seats]).reshape(-1,2)
    cells,vals=survey.ground_observations((*lo,*hi))
    mask=np.linalg.norm(cells[:,None]-centers,axis=-1).min(axis=1)<7
    cells=cells[mask];ref=survey.reference_ground(*cells.T)
    stats={};walking_heights=[]
    for key,d in [('before',before),('after',after)]:
        scene=trimesh.load_scene(d/"campus.glb",process=False)
        def heights(node,xy):
            t,k=scene.graph[node]
            off=t[:3,3]+m["assembled_origin_east_up_south_m"]
            return mesh_heights(scene.geometry[k],xy-off[[0,2]])+off[1]
        land="r02_c09_ground"
        walking_heights.append(heights(land,paths))
        ground=heights(land,feet)
        # Invert the local metal mesh to raycast upwards from underneath each leg.
        metal="r02_c09_metal_5";t,k=scene.graph[metal];mesh=scene.geometry[k].copy()
        off=t[:3,3]+m["assembled_origin_east_up_south_m"]
        starts=np.c_[feet[:,0],np.full(len(feet),120.),feet[:,1]]-off
        pos,rays,_=mesh.ray.intersects_location(starts,np.tile([0,1,0],(len(feet),1)),multiple_hits=False)
        if len(rays)!=len(feet):raise ValueError("Missing physical foot")
        gap=pos[:,1]+off[1]-ground[rays]
        err=np.abs(heights(land,cells)-ref)
        stats[key]=dict(older_cells=int(np.isfinite(err).sum()),older_mae_m=float(np.nanmean(err)),
                        bench_foot_gap_range_m=[float(gap.min()),float(gap.max())])
    change=np.abs(np.diff(walking_heights,axis=0))
    stats['mapped_circulation']=dict(samples=len(paths),max_ground_change_m=float(change.max()) if len(paths) else None,
                                      changed_over_2cm=int((change>.02).sum()))
    (after/"terrace-readback.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("before","after","contacts"):p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
