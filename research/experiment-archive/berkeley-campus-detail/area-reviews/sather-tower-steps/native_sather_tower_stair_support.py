"""Close the visible underside gaps below the existing Sather Tower brick treads."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import shapely
from shapely import Polygon
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from benchmark_native import children_by_name,geometry_columns
from check_sather_tower_step import ORIGIN,load_native,mesh_heights,sha_file,source_data
from native_davis_west import read_mesh_blob
from worldblox.studio_preview import pack_node

NODE="r02_c05_sather_tower_stair_brick_underfill"
BRICK="r02_c05_brick_2"
BRICK_SHA="5c7b2131796b6b32a3d73f2e2ace4e9fad357e26d34711e4b2700b95c921a3da"
RAIL="r02_c05_metal_7"
RAIL_SHA="d34b3fcd04889f6a37fc6f4c79efe5bcc2d7058781d4142d9a0785d559af5888"
SCALE=.28


def triangle_mesh(positions):
    xyz=positions.reshape(-1,3)
    return trimesh.Trimesh(xyz,np.arange(len(xyz)).reshape(-1,3),process=False)


def frame(ctx,parts,nodes):
    line=ctx["stair"]
    a,b=np.asarray(line.coords)[[0,-1]]
    ax=(b-a)/line.length
    cross=ax[::-1]*[-1,1]
    marks=np.linspace(0,line.length,20)
    xy=a+((marks[:-1]+marks[1:])*.5)[:,None]*ax
    entry,raw_xyz,raw=next(v for v in parts.values() if v[0]["node"]==BRICK)
    if sha256(raw).hexdigest()!=BRICK_SHA:
        raise ValueError("Sather original brick flight changed")
    rail=next(row for row in nodes[0]["meshes"] if row["node"]==RAIL)
    h=read_mesh_blob(nodes[1][rail["key"]],rail["key"])
    if sha256(h).hexdigest()!=RAIL_SHA:
        raise ValueError("Sather original rail changed")
    stock=triangle_mesh(raw_xyz)
    targets=mesh_heights(stock,xy)
    if not np.isfinite(targets).all() or np.max(abs(np.diff(targets)))>.33:
        raise ValueError("Sather measured set lacks a complete 19-tread sequence")
    terrain_xyz=np.concatenate([v[1] for v in parts.values() if v[0]["node"]=="r02_c05_ground"])
    earth=triangle_mesh(terrain_xyz)
    floor=mesh_heights(earth,xy)
    if not np.isfinite(floor).all():
        raise ValueError("Sather stair lower envelope has missing support")
    return a,ax,cross,marks,targets,stock,earth,entry,raw,raw_xyz,float(min(floor.min(),targets.min())-.09)


def underfill(a,ax,across,marks,targets,bottom):
    side=np.array([(marks[0]+.001,bottom),(marks[-1]-.001,bottom)]+[
         (max(marks[0]+.001,min(marks[-1]-.001,s)),targets[k]-.036)
         for k in range(len(targets)-1,-1,-1) for s in (marks[k+1],marks[k])])
    poly=Polygon(side)
    flat=trimesh.creation.extrude_polygon(poly,height=1.665,engine="earcut")
    s,h,w=flat.vertices.T.copy()
    p=a+s[:,None]*ax+(w-1.665/2)[:,None]*across
    flat.vertices=np.c_[p[:,0],h,p[:,1]]
    flat.fix_normals()
    if not flat.is_volume:
        raise ValueError("Sather stair support needs one closed solid")
    return flat


def texture(closed,old,blob,axis,cross):
    positions=closed.triangles
    info,xyz=old
    native=geometry_columns(info,blob)
    normals=native[1].mean(axis=1)
    new_norm=closed.face_normals
    uv=np.zeros((*positions.shape[:2],2))
    for tangent,mode in ((axis,"front"),(cross,"side"),(np.array([1.,0.]),"top")):
        coords=lambda v:np.stack((v[:,:,[0,2]]@tangent,v[:,:,1]),axis=-1)
        if mode=="top":
            old_mask=abs(normals[:,1])>.995
            active=abs(new_norm[:,1])>.995
            xyz_old=xyz[:,:,[0,2]]
            xyz_new=positions[:,:,[0,2]]
        else:
            # Face normals point crosswise to the texture direction.
            old_mask=(abs(normals[:,1])<.006)&(abs(normals[:,[0,2]]@tangent)<.012)
            active=(abs(new_norm[:,1])<.006)&(abs(new_norm[:,[0,2]]@tangent)<.012)
            xyz_old,xyz_new=coords(xyz),coords(positions)
        if not old_mask.any() or not active.any():
            raise ValueError(f"Sather texture donor is missing {mode} faces")
        p=xyz_old[old_mask].reshape(-1,2)
        old_uv=native[2][old_mask].reshape(-1,2)
        model=np.linalg.lstsq(np.c_[p,np.ones(len(p))],old_uv,rcond=None)[0]
        q=xyz_new[active].reshape(-1,2)
        uv[active]=(np.c_[q,np.ones(len(q))]@model).reshape(-1,3,2)
    uv[:,:,1]=1-uv[:,:,1]
    result=triangle_mesh(positions)
    result.visual=TextureVisuals(uv=uv.reshape(-1,2),material=PBRMaterial())
    return result


def probes(a,ax,cross,marks,targets,stock,earth,mesh):
    s=np.sort(np.r_[.015,marks[1:-1]-.012,marks[1:-1]+.012,marks[-1]-.015,(marks[:-1]+marks[1:])*.5])
    wid=np.linspace(-.73,.73,13)
    pos=a+s[:,None,None]*ax+wid[None,:,None]*cross
    points=pos.reshape(-1,2)
    prior=np.fmax(mesh_heights(stock,points),mesh_heights(earth,points))
    new=np.fmax(prior,mesh_heights(mesh,points))
    np.testing.assert_allclose(new,prior,atol=.00005,rtol=0)
    below=soup_lower(mesh)
    under=mesh_heights(below,points)
    support=mesh_heights(earth,points)-under
    if not np.isfinite(support).all() or support.min()<.02:
        raise ValueError("Sather stair underfill is missing original terrain support")
    faces=mesh.triangles
    facing=mesh.face_normals[:,[0,2]]@ax
    physical=faces[facing>.95]
    touched=[]
    for s,h0,h1 in zip(marks[1:-1],targets[:-1],targets[1:]):
        if h0-h1<.15:
            continue
        at=(physical[:,:,[0,2]]-a)@ax
        side=physical[np.max(abs(at-s),axis=1)<.001]
        if not len(side) or side[:,:,1].max()<h0-.040:
            raise ValueError("Sather existing stair rise lacks a closed support face")
        touched.append(float(s))
    return {"unchanged_top_probes":len(points),"support_probes":len(points),
            "minimum_terrain_overlap_m":float(support.min()),"enclosed_tall_riser_count":len(touched)}


def soup_lower(mesh):
    return trimesh.Trimesh(mesh.vertices,mesh.faces[:,::-1],process=False)


def patch(source,dest):
    if source.resolve()==dest.resolve() or dest.exists():
        raise FileExistsError("Choose an unused Sather stair support output")
    ctx=source_data()
    tree,nodes,manifest,meta,old=load_native(source)
    geometry=nodes["Geometry"]
    if any(m["node"]==NODE for m in meta["meshes"]):
        raise ValueError("Sather stair support already present")
    a,ax,cross,marks,targets,stock,earth,brick,raw,world,bottom=frame(ctx,old,(meta,children_by_name(geometry)))
    hull=underfill(a,ax,cross,marks,targets,bottom)
    local=texture(hull,(brick,world),raw,ax,cross).apply_translation(-ORIGIN)
    count=len(meta["meshes"])
    pack_node(np.eye(4),local,{},np.zeros(3),SCALE,geometry,nodes["Images"],meta,NODE,None)
    if len(meta["meshes"])!=count+1:
        raise ValueError("Sather closed underfill requires one native mesh")
    new=meta["meshes"][-1]
    new.update({"walkable":True,"maps":brick["maps"].copy()})
    meta["triangles"]+=len(hull.faces)
    meta["sources"].append({"variant":"Supported Sather Tower brick stair treads",
                            "native_treads":19,"original_tread_heights_preserved":True})
    manifest.text=json.dumps(meta,separators=(",",":"))
    with NamedTemporaryFile(prefix=".sather-underfill-",suffix=".rbxlx",dir=dest.parent,delete=False) as t:
        pending=Path(t.name)
    try:
        tree.write(pending,encoding="utf-8",xml_declaration=True)
        del tree,nodes,geometry
        _,copied,_,stored,_=load_native(pending)
        record=next(row for row in stored["meshes"] if row["node"]==NODE)
        data=read_mesh_blob(children_by_name(copied["Geometry"])[record["key"]],record["key"])
        coords=(geometry_columns(record,data)[0].astype(float)+record["center"])*SCALE+ORIGIN
        np.testing.assert_allclose(coords,hull.triangles,rtol=0,atol=.000014)
        checked=probes(a,ax,cross,marks,targets,stock,earth,triangle_mesh(coords))
        os.link(pending,dest)
    finally:
        pending.unlink(missing_ok=True)
    return {"node":NODE,"new_key":new["key"],"faces":len(hull.faces),"source":str(source),
            "output":str(dest),"place_sha256":sha_file(dest),"checks":checked}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--receipt",type=Path,required=True)
    args=parser.parse_args()
    result=patch(args.source,args.output)
    args.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
