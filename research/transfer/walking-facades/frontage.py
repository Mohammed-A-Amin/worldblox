"""Rank the first visible building meshes from the fixed pedestrian cameras."""
import json
import re
from pathlib import Path
import sys
import numpy as np
import trimesh


def rank(base):
    manifest=json.loads((base/"manifest.json").read_bytes())
    names={f["id"]:f.get("name") for f in manifest["features"]}
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    cameras=json.loads((base/"cameras.json").read_bytes())
    result=[]
    for cam in cameras:
        eye=np.asarray(cam["eye"]);view=np.asarray(cam["target"])-eye;view/=np.linalg.norm(view)
        right=np.cross(view,[0.,1.,0.]);right/=np.linalg.norm(right);up=np.cross(right,view)
        x,y=np.meshgrid((np.arange(80)+.5)/80*2-1,(np.arange(52)+.5)/52*2-1)
        rays=view+.75*x.ravel()[:,None]*right+.75*(52/80)*y.ravel()[:,None]*up
        rays/=np.linalg.norm(rays,axis=1)[:,None]
        current=np.full(len(rays),180.);owners=np.full(len(rays),"",dtype=object)
        wall=np.zeros(len(rays),bool)
        for node in sorted(scene.graph.nodes_geometry):
            tf,key=scene.graph[node]; mesh=scene.geometry[key]
            if not np.allclose(tf[:3,:3],np.eye(3)):raise ValueError(node)
            local=eye-tf[:3,3]
            ts=(mesh.bounds[:,None,:]-local)/rays
            front=np.max(np.min(ts,axis=0),axis=1)
            back=np.min(np.max(ts,axis=0),axis=1)
            ids=np.flatnonzero((np.maximum(front,0)<=back)&(front<current))
            if not len(ids):continue
            pts,ix,tri=mesh.ray.intersects_location(np.tile(local,(len(ids),1)),rays[ids],multiple_hits=False)
            if not len(ix):continue
            dist=np.linalg.norm(pts-local,axis=1)
            ix=ids[ix]; keep=dist<current[ix]
            current[ix[keep]]=dist[keep];owners[ix[keep]]=node
            wall[ix[keep]]=abs(mesh.face_normals[tri[keep],1])<.25
        rows=[]
        for node in set(owners[wall]):
            fid=re.search(r"_([wr]\d+)_",node)
            if not fid:continue
            mask=wall&(owners==node)
            if mask.sum()<3:continue
            xy=eye+current[mask,None]*rays[mask]
            rows.append(dict(host=fid[1],name=names.get(fid[1]),node=node,wall_rays=int(mask.sum()),
                             median_distance_m=float(np.median(current[mask])),world_sample_m=(np.median(xy,axis=0)+manifest["assembled_origin_east_up_south_m"]).tolist()))
        result.append(sorted(rows,key=lambda r:-r["wall_rays"]))
    return result


if __name__=="__main__":
    print(json.dumps(rank(Path(sys.argv[1])),indent=2))
