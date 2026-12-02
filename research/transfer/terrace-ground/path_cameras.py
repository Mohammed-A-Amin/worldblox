"""Place matched comparison cameras on mapped walking routes with an unobstructed view."""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
import trimesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights


def cameras(base,after,tiles=None):
    m=json.loads((base/"manifest.json").read_bytes());origin=np.array(m["assembled_origin_east_up_south_m"])
    grid=Grid(m["bounds_wsen"]);_,sc,_=load_map(grid,Path('.cache/osm'))
    scenes=[trimesh.load_scene(x/"campus.glb",process=False) for x in (base,after)]
    chosen=[]
    source=json.loads((after/"sources.json").read_bytes())["wall_terrain_transfer"]
    for r in sorted(source["trial"],key=lambda r:-r["primary_selection_m"]):
        c=np.array(r["center"]);tile=r["tile"];node=tile+"_ground"
        if tiles and tile not in tiles:continue
        if node not in source["patched_nodes"]:continue
        lines=[f.centerline for f in sc.features if f.kind=="road" and f.centerline is not None and
               f.tags.get("highway") in {"footway","pedestrian","path"} and f.centerline.distance(shapely.Point(c))<14]
        options=[]
        for line in lines:
            for t in np.arange(.25,line.length,.75):
                xy=np.array(line.interpolate(t).coords[0]);d=np.linalg.norm(xy-c)
                if 5<=d<15:options.append(xy)
        if not options:continue
        xy=np.array(options)
        old=scenes[0];t,k=old.graph[node];off=t[:3,3]+origin
        target_h=mesh_heights(old.geometry[k],c[None]-off[[0,2]])[0]+off[1]
        surface=mesh_heights(old.geometry[k],xy-off[[0,2]])+off[1]
        for name in old.graph.nodes_geometry:
            if name.startswith(tile+"_") and any('_'+mat+'_' in name for mat in ('asphalt','concrete','brick','stone','pavers','gravel')):
                pose,k=old.graph[name];shift=pose[:3,3]+origin
                surface=np.fmax(surface,mesh_heights(old.geometry[k],xy-shift[[0,2]])+shift[1])
        ok=np.isfinite(surface)&(abs(surface-target_h)<2.3)
        if not ok.any():continue
        eyes=np.c_[xy[ok,0],surface[ok]+1.65,xy[ok,1]]-origin
        target=np.array([c[0],target_h+.75,c[1]])-origin
        lengths=np.linalg.norm(eyes-target,axis=1);dirs=(target-eyes)/lengths[:,None]
        visible=np.ones(len(eyes),bool)
        for s in scenes:
            for name in s.graph.nodes_geometry:
                if not name.startswith(tile+"_") or not visible.any():continue
                pose,k=s.graph[name];mesh=s.geometry[k].copy();mesh.apply_transform(pose)
                subset=np.flatnonzero(visible)
                if np.any(mesh.bounds[1]<np.minimum(eyes[subset].min(0),target)) or np.any(mesh.bounds[0]>np.maximum(eyes[subset].max(0),target)):continue
                loc,ray,_=mesh.ray.intersects_location(eyes[subset],dirs[subset],multiple_hits=False)
                if len(ray):
                    hit=subset[ray];visible[hit[np.linalg.norm(loc-eyes[hit],axis=1)<lengths[hit]-.45]]=False
        if not visible.any():continue
        score=abs(lengths-9)+abs(eyes[:,1]-target[1]);score[~visible]=np.inf
        chosen.append(dict(way=r["way"],target=target.tolist(),eye=eyes[np.argmin(score)].tolist()))
        if tiles and len(tiles)==1:
            first=eyes[np.argmin(score)]
            score[np.linalg.norm(eyes-first,axis=1)<3]=np.inf
            if np.isfinite(score).any():chosen.append(dict(way=r["way"],target=target.tolist(),eye=eyes[np.argmin(score)].tolist()))
        if len(chosen)==2:break
    if len(chosen)!=2:raise ValueError("Missing second clear walking camera")
    (after/"cameras.json").write_text(json.dumps(chosen,indent=2)+"\n")
    print([r["way"] for r in chosen])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path);p.add_argument("after",type=Path)
    p.add_argument("--tiles",nargs="+")
    cameras(**vars(p.parse_args()))
