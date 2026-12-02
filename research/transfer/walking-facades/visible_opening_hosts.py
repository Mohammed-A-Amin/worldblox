"""Use the first surface in the campus mesh to assign street detections to exterior wall runs."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np
import pycolmap as pc
import trimesh
from shapely.geometry import LineString, Point

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.export import write_json


def cast(scene,eye,rays):
    nearest=np.full(len(rays),150.)
    hits=[None]*len(rays)
    for name in scene.graph.nodes_geometry:
        tf,key=scene.graph[name]
        mesh=scene.geometry[key];inv=np.linalg.inv(tf)
        start=trimesh.transform_points([eye],inv)[0];local=rays@inv[:3,:3].T
        with np.errstate(divide="ignore",invalid="ignore"):
            ts=(mesh.bounds[:,None,:]-start)/local
        near=ts.min(0).max(1);far=ts.max(0).min(1)
        indices=np.where((np.maximum(0,near)<=far)&(near<nearest))[0]
        if not len(indices):continue
        pt,ids,faces=mesh.ray.intersects_location(np.tile(start,(len(indices),1)),local[indices],multiple_hits=False)
        for i,p,f in zip(indices[ids],pt,faces):
            world=trimesh.transform_points([p],tf)[0]
            dist=np.linalg.norm(world-eye)
            if dist>=nearest[i]:continue
            nearest[i]=dist
            normal=mesh.face_normals[f]@inv[:3,:3]
            hits[i]=(name,world,normal/np.linalg.norm(normal))
    return hits


def run(base,root,detections,out):
    m=json.loads((base/"manifest.json").read_bytes());origin=np.array(m["assembled_origin_east_up_south_m"])
    sc=trimesh.load_scene(base/"campus.glb",process=False)
    polys={k:p for k,p,_ in load_map(Grid(m["bounds_wsen"]),Path(".cache/osm"))[0]}
    align=next(r for r in json.loads((root/"paint-registration.json").read_bytes()) if r.get("fit")=="paint and mapped hydrant")
    basis,offset=map(np.array,(align["world_basis"],align["world_origin"]))
    model=pc.Reconstruction(root/"sparse/0");images={im.name[:-4]:im for im in model.images.values()}
    frames=json.loads(detections.read_bytes())["images"];rows=[]
    for frame,preds in frames.items():
        im=images[frame];cam=model.camera(im.camera_id);pose=im.cam_from_world()
        eye=im.projection_center()@basis+offset
        coords=[];boxes=preds["sliced"]
        for b in boxes:
            lo,hi=np.split(np.array(b["box"]),2)
            coords.extend(lo+(hi-lo)*np.array([[.5,.5],[.35,.35],[.65,.35],[.35,.65],[.65,.65]]))
        if not coords:continue
        dirs=np.c_[cam.cam_from_img(np.array(coords)),np.ones(len(coords))]@pose.rotation.matrix()@basis
        hits=cast(sc,eye-origin,dirs/np.linalg.norm(dirs,axis=1)[:,None])
        for index,box in enumerate(boxes):
            votes=Counter()
            for hit in hits[5*index:5*(index+1)]:
                if not hit:continue
                name,p,normal=hit;fid=re.search(r"_([wr]\d+)_",name)
                if not fid or abs(normal[1])>.2 or fid[1] not in polys:continue
                poly=polys[fid[1]]
                if poly.geom_type!="Polygon":continue
                xy=(p+origin)[[0,2]];ring=np.array(poly.exterior.coords)
                candidates=[]
                for j,(a,b) in enumerate(zip(ring,ring[1:])):
                    axis=b-a;l=np.linalg.norm(axis)
                    if l<.5 or abs(axis@normal[[0,2]])>.2*l:continue
                    candidates.append((LineString([a,b]).distance(Point(xy)),j))
                if candidates and min(candidates)[0]<.35:votes[(fid[1],min(candidates)[1])]+=1
            best=votes.most_common(1)
            rows.append(dict(frame=frame,box_index=index,host=list(best[0][0]) if best and best[0][1]>=4 else None,
                             support=best[0][1] if best else 0))
    write_json(out,rows)
    print(Counter(str(r["host"]) for r in rows))

if __name__=="__main__":run(*map(Path,sys.argv[1:]))
