"""Freeze local Berkeley review poses and export matched scene excerpts for rendering."""

import argparse
from pathlib import Path

import numpy as np
import shapely
import trimesh

from realism_study import read
from worldblox.experiment import mesh_heights
from worldblox.export import store_glb, write_json
from worldblox.grid import Grid, METERS_PER_STUD
from worldblox.mapdata import load_map


# Local east, up and south coordinates on the frozen campus map and lidar datum.
# The crops extend well beyond the visible structures and their terrain approaches.
VIEWS = {
    "Durant steps": ((588.5,83.0,466.8),(592.1,81.1,470.6),62,105),
    "Hilgard steps": ((334.4,83.1,234.1),(326.8,81.0,231.4),57,105),
    "Memorial Stadium": ((1280.,221.,621.),(1437.,132.,486.),51,335),
    "Hearst Greek Theatre": ((1205.,187.,264.),(1125.,125.,194.),52,218),
    "Sather Tower": ((741.,154.,438.),(808.,145.,371.),59,190),
}


def freeze_cameras(output, region):
    manifest = read(region/"Rebuilt/geometry/manifest.json")
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])
    cameras = {}
    for name, (eye,target,fov,radius) in VIEWS.items():
        cameras[name] = dict(eye=((np.asarray(eye)-origin)/METERS_PER_STUD).tolist(),
                             target=((np.asarray(target)-origin)/METERS_PER_STUD).tolist(),
                             fov=fov,crop_radius_m=radius)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/"Refinement cameras.json",cameras)


def crop_review(output, model, arm):
    source = trimesh.load_scene(model,process=False)
    copies = {}
    for name,pose in read(output/"Refinement cameras.json").items():
        target = np.asarray(pose["target"])[[0,2]]*METERS_PER_STUD
        radius = pose["crop_radius_m"]
        copies[name] = (trimesh.Scene(),target-radius,target+radius)
    for node in sorted(source.graph.nodes_geometry):
        tf,key = source.graph[node]
        mesh = source.geometry[key]
        bounds = trimesh.transform_points(trimesh.bounds.corners(mesh.bounds),tf)[:,[0,2]]
        low,high = bounds.min(axis=0),bounds.max(axis=0)
        for scene, west_north, east_south in copies.values():
            if np.all(low<=east_south) and np.all(high>=west_north):
                if key not in scene.geometry:
                    scene.geometry[key] = mesh
                scene.graph.update(frame_to=node,matrix=tf,geometry=key)
    scratch=output/"Review excerpts"
    scratch.mkdir(exist_ok=True)
    for key,(scene,_,_) in copies.items():
        path=scratch/(key+" - "+arm+".glb")
        store_glb(scene,path)
        print(f"{key} {arm}: {len(scene.graph.nodes_geometry):,} nodes",flush=True)


def audit_terrain_seams(output, baseline):
    """Compare both sides of every seam on the reloaded visible campus terrain."""
    after = output/"Rebuilt/Measured scene.glb"
    old = baseline/"Rebuilt/geometry/campus.glb"
    manifest=read(baseline/"Rebuilt/geometry/manifest.json")
    grid=Grid(manifest["bounds_wsen"])
    origin=np.asarray(manifest["assembled_origin_east_up_south_m"])[[0,2]]
    features,_,_=load_map(grid,Path(".cache/osm"),building_passages=True)
    # The hidden ground underneath the stadium may cross tile borders. A cell touching this
    # excavation can be affected by the height of a nearby corner even outside the cut mask.
    stadium=shapely.union_all([p for _,p,tags in features
                               if tags.get("building")=="stadium" and p.interiors]).buffer(6.4)
    models=[trimesh.load_scene(path,process=False) for path in (old,after)]
    tiles=list(grid.tiles())
    terrain=[{} for _ in models]
    for scene,parts in zip(models,terrain,strict=True):
        for tile in tiles:
            matrix,key=scene.graph[tile.key+"_ground"]
            parts[tile.key]=scene.geometry[key].copy().apply_transform(matrix)
    probes=0
    changes, gaps, unchanged=[], [], []
    adjusted_edges=0
    for tile in tiles:
        west,north,east,south=tile.bounds
        for axis, has_neighbor, neighbor, edge, span in (
            (0,tile.col>0,f"r{tile.row:02d}_c{tile.col-1:02d}",west,(north,south)),
            (1,tile.row>0,f"r{tile.row-1:02d}_c{tile.col:02d}",north,(west,east)),
        ):
            if not has_neighbor:
                continue
            seam=np.empty((19,2))
            seam[:,axis]=edge
            seam[:,1-axis]=np.linspace(span[0]+.01,span[1]-.01,len(seam))
            outside=~shapely.intersects_xy(stadium,*seam.T)
            seam-=origin
            older,current=[],[]
            for key,direction in ((tile.key,1),(neighbor,-1)):
                samples=np.stack((seam.copy(),seam.copy()))
                samples[:,:,axis]+=direction*np.array([.003,.009])[:,None]
                pair=[]
                for parts in terrain:
                    heights=mesh_heights(parts[key],samples.reshape(-1,2)).reshape(2,-1)
                    if not np.isfinite(heights).all():
                        raise ValueError("A terrain edge lost surface coverage at "+key)
                    # Extend the two samples across the last millimeters of the same facet.
                    pair.append(1.5*heights[0]-.5*heights[1])
                older.append(pair[0])
                current.append(pair[1])
                probes+=len(seam)
            delta=np.abs(np.asarray(older)-np.asarray(current))
            changes.append(float(delta.max()))
            gaps.append(float(np.max(np.abs(current[0]-current[1]))))
            if outside.any():
                unchanged.append(float(delta[:,outside].max()))
            adjusted_edges+=int(delta.max()>.005)
    result=dict(shared_edges=len(changes),paired_probes=probes,max_tiled_gap_m=max(gaps),
                max_change_outside_stadium_m=max(unchanged),edges_with_stadium_grade_changes=adjusted_edges,
                max_change_at_stadium_seams_m=max(changes))
    write_json(output/"Terrain seam readback.json",result)
    if max(gaps)>.005 or max(unchanged)>.005:
        raise ValueError(f"Terrain seam check failed: {result}")
    print(f"Reopened terrain audit {result}",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--freeze",type=Path,help="Read the baseline assembly origin")
    parser.add_argument("--model",type=Path,help="Assembly to crop")
    parser.add_argument("--arm",choices=["Before","After"])
    parser.add_argument("--audit",type=Path,help="Compare the reloaded terrain edges with this baseline build")
    args=parser.parse_args()
    if args.freeze:
        freeze_cameras(args.output,args.freeze)
    if args.model:
        if not args.arm:
            parser.error("--model requires --arm")
        crop_review(args.output,args.model,args.arm)
    if args.audit:
        audit_terrain_seams(args.output,args.audit)
