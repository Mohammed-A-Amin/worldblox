"""Probe the vertical faces of terminal stairs before and after extending the underside."""
import json
import sys
from pathlib import Path
import numpy as np
import trimesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.campus_building_grade import _world_mesh
from worldblox.export import write_json


def run(before,after):
    m=json.loads((after/"manifest.json").read_bytes());g=Grid(m["bounds_wsen"])
    _,s,_=load_map(g,Path(".cache/osm"));fs={f.id:f for f in s.features}
    src=json.loads((after/"sources.json").read_bytes());origin=np.asarray(m["assembled_origin_east_up_south_m"])
    scenes=[trimesh.load_scene(p/"campus.glb",process=False) for p in (before,after)]
    mesh_cache={};results=[];cams=[]
    for r in src["terminal_riser_closures"]:
        n=r["node"]
        if n not in mesh_cache:mesh_cache[n]=[_world_mesh(s,[n],origin) for s in scenes]
        stair=fs[r["stair"]].centerline
        if r["stair_end"]==-1:stair=stair.reverse()
        xy=np.asarray(stair.coords[0]);axis=np.asarray(stair.interpolate(.2).coords[0])-xy;axis/=np.linalg.norm(axis)
        across=axis[::-1]*[1,-1]
        starts=[];dirs=[]
        for k,h in zip((-1,0,1),r["path_lanes_m"]):
            pt=xy-.09*axis+k*r["offset_m"]*across
            for fraction in np.linspace(.03,.97,11):
                starts.append([pt[0],h+fraction*(r["top_m"]-h),pt[1]])
                dirs.append([axis[0],0,axis[1]])
        starts=np.array(starts);dirs=np.array(dirs)
        counts=[]
        all_counts=[]
        for mesh in mesh_cache[n]:
            hits,idx,_=mesh.ray.intersects_location(starts,dirs,multiple_hits=False)
            counts.append(int((abs(np.linalg.norm(starts[idx]-hits,axis=1)-.09)<.025).sum()))
            hits,idx,_=mesh.ray.intersects_location(starts,dirs,multiple_hits=True)
            near=abs(np.linalg.norm(starts[idx]-hits,axis=1)-.09)<.025
            all_counts.append(len(np.unique(idx[near])))
        results.append(dict(stair=r["stair"],path=r["path"],probes=len(starts),hits=counts,all_intersections=all_counts))
        if len(cams)<3 and counts[1]>counts[0]:
            path=fs[r["path"]].centerline
            if r["path_end"]==-1:path=path.reverse()
            eye=np.array(path.interpolate(min(2.3,path.length*.8)).coords[0])
            cams.append(dict(eye=([eye[0],h+1.5,eye[1]]-origin).tolist(),target=([xy[0],r["top_m"]+.10,xy[1]]-origin).tolist()))
    write_json(after/"cameras.json",cams)
    return results


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
