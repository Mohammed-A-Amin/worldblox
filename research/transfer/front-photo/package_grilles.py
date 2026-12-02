"""Emit photo-measured grille centerlines as relief on existing survey-registered panels."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import trimesh

from hashlib import sha1
from flutes import fit_shafts,shaft_meshes
from package import RoofAssembly, append_mesh, digest, frame, linear_colors, mesh_heights, verify, write_json


def package(base,registration,fits,strip,cameras,out,photo=None):
    read=lambda path:json.loads(path.read_bytes())
    survey=read(registration)
    records=read(fits)
    sources=read(base/"sources.json")
    manifest=read(base/"manifest.json")
    quality=read(base/"quality.json")
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    host,=[n for n in scene.graph.nodes_geometry if "_"+survey["feature"]+"_" in n and n.endswith("_building")]
    tile,=[r for r in manifest["tiles"] if host.startswith(r["id"]+"_")]
    node=tile["id"]+"_registered_bays"
    t,key=scene.graph[node]
    local=frame(np.load(strip))@trimesh.transformations.translation_matrix(manifest["assembled_origin_east_up_south_m"])@t
    panels=scene.geometry[key].copy()
    panels.apply_transform(local)
    meshes=[]
    checks=[]
    for r in records:
        if not r["accepted"]:
            continue
        x0,y0,x1,y1=r["extent"]
        if r["candidate"]=="transom":
            entry=survey["entries"][r["index"]]
            left,right=entry["station_m"]
            top=entry["head_m"]
            bottom=sources["entrance_canopies"]["faces"][r["index"]]["top_m"]
        else:
            left,right=[survey["canopy_center_station_m"]+(x-430)*survey["x_m_per_pixel"] for x in (x0,x1)]
            top,bottom=[survey["threshold_primary_m"]+(551-y)*survey["y_m_per_pixel"] for y in (y0,y1)]
        for endpoints in r["segments"]:
            px,py=np.array(endpoints).T
            x=left+(right-left)*(px-x0)/(x1-x0)
            z=top+(bottom-top)*(py-y0)/(y1-y0)
            # Use the backing surface away from its edge frame at each station.
            depth=mesh_heights(panels,np.c_[np.clip(x,left+.15,right-.15),np.full(2,(top+bottom)/2)])
            if not np.isfinite(depth).all():
                raise ValueError("Unresolved transom support")
            a,b=np.c_[x,depth+.025,z]
            delta=b-a
            length=np.linalg.norm(delta)
            axis=delta/length
            cross=np.cross([0,1,0],axis)
            cross/=np.linalg.norm(cross)
            pose=np.eye(4)
            pose[:3,:3]=np.stack([cross,np.cross(axis,cross),axis],axis=1)
            pose[:3,3]=(a+b)/2
            mesh=trimesh.creation.box(extents=[.070,.062,length],transform=pose)
            mesh.visual.vertex_colors=linear_colors([[85,86,88,255]])[0]
            meshes.append(mesh)
            checks.append(pose[[0,2],3])
    bar_count=len(meshes)
    shafts=[]
    if photo:
        if sha1(photo.read_bytes()).hexdigest()!=survey["photo_sha1"]:
            raise ValueError("Shaft survey photo checksum mismatch")
        shafts=fit_shafts(photo,survey)
        shell=scene.geometry[scene.graph[host][1]].copy()
        shell.apply_transform(local)
        for body in shaft_meshes(shafts,survey,shell):
            checks.append(body.bounds.mean(axis=0)[[0,2]])
            meshes.append(body)
    grille=trimesh.util.concatenate(meshes)
    expected=mesh_heights(grille,np.array(checks))
    if not np.isfinite(expected).all():
        raise ValueError("Missing grille at fitted centerline")
    grille.apply_transform(np.linalg.inv(local))
    new_name=tile["id"]+"_transom_grilles"
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log"))
    for path in (out/tile["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        append_mesh(raw,new_name,grille,node)
        raw.write(path)
        loaded=trimesh.load_scene(path,process=False)
        check=loaded.geometry[loaded.graph[new_name][1]].copy()
        check.apply_transform(local)
        np.testing.assert_allclose(mesh_heights(check,np.array(checks)),expected,rtol=0,atol=.0001)
    faces=len(grille.faces)
    tile.update(sha256=digest(out/tile["glb"]),triangles=tile["triangles"]+faces,meshes=tile["meshes"]+1)
    manifest.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    quality["triangles"]+=faces
    quality["mesh_count"]+=1
    quality["largest_mesh_triangles"]=max(faces,quality["largest_mesh_triangles"])
    sources["transom_grilles"]=dict(source=sources["registered_bays"]["photo"],author="Daniel L. Lu (dllu)",
        license="https://creativecommons.org/licenses/by-sa/4.0/",changes="Repeated image lines reconstructed as solid bars.",
        bars=bar_count,fluted_shafts=shafts,triangles=faces,panel_tests=records,priors="Bar thickness, projection and material color, shaft projection, flute depth and simplified end profiles are estimates.")
    for filename,obj in (("sources",sources),("manifest",manifest),("quality",quality),("cameras",read(cameras))):
        write_json(out/(filename+".json"),obj)
    verify(out)
    print(bar_count,"bars;",len(shafts),"shafts;",faces,"triangles; tile and assembly centerline checks passed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("base","registration","fits","strip","cameras","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--photo",type=Path)
    package(**vars(parser.parse_args()))
