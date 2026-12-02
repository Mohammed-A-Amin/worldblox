"""Lower a measured interference inside the deck, tapering back to the original creek."""
import argparse
import json
import shutil
from pathlib import Path

import manifold3d as mf
import numpy as np
import shapely
import trimesh
from shapely.affinity import translate

from auto_package import RoofAssembly, set_mesh, digest, write_json, verify
from deck_exposure import connections, read_heights


def displaced(mesh, footprint, drop, taper):
    """Split the closed water solid before warping so distant triangles stay on their plane."""
    if not mesh.is_volume:
        raise ValueError("Water must be a closed solid")
    solid = mf.Manifold(mf.Mesh64(mesh.vertices,mesh.faces.astype(np.uint64)))
    low, high = mesh.bounds[:,1]

    def prism(poly):
        tool = trimesh.creation.extrude_polygon(poly,height=high-low+2)
        tool.apply_transform([[1,0,0,0],[0,0,1,low-1],[0,1,0,0],[0,0,0,1]])
        return mf.Manifold(mf.Mesh64(tool.vertices,tool.faces.astype(np.uint64)))

    near, outside = solid.split(prism(footprint.buffer(taper,join_style="mitre")))
    core, ring = near.split(prism(footprint))

    def lower(vertices):
        v = np.array(vertices,copy=True)
        dist = shapely.distance(shapely.points(v[:,[0,2]]),footprint)
        # Use distance to both actual polygon boundaries, including mitered corners.
        outer = footprint.buffer(taper,join_style="mitre").boundary
        remaining = shapely.distance(shapely.points(v[:,[0,2]]),outer)
        v[:,1] -= drop * remaining/(dist+remaining)
        return v

    result = (outside + ring.warp_batch(lower) + core.translate((0,-drop,0))).to_mesh64()
    out = trimesh.Trimesh(result.vert_properties[:,:3],result.tri_verts,process=True)
    if not out.is_volume or len(out.faces)>20000:
        raise ValueError("Invalid localized water mesh")
    colors = np.unique(mesh.visual.vertex_colors,axis=0)
    if len(colors)!=1:
        raise ValueError("Expected a uniform original water material")
    out.visual.vertex_colors=colors[0]
    return out


def run(source, landscape, out):
    grid,net,_,_=connections(source,Path(".cache/osm"))
    manifest=json.loads((landscape/"manifest.json").read_bytes())
    grades=json.loads((landscape/"auto-bridge-grade.json").read_bytes())
    source_scene=trimesh.load_scene(source/"campus.glb",process=False)
    assembly=RoofAssembly((landscape/"campus.glb").read_bytes())
    shutil.copytree(landscape,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log","*exposure*.json","bank-comparison.json","walking-joins.json"))
    quality=json.loads((landscape/"quality.json").read_bytes())
    receipt={}
    for tile in manifest["tiles"]:
        boundary=shapely.box(*tile["bounds_east_south_m"])
        bridges=[k for k,v in grades.items() if v["status"]=="packaged" and boundary.covers(net[k].geometry)]
        if not bridges:continue
        local=RoofAssembly((landscape/tile["glb"]).read_bytes())
        for node in local.nodes:
            if "_water_" not in node:continue
            transform,key=source_scene.graph[node]
            offset=np.asarray(manifest["assembled_origin_east_up_south_m"])+transform[:3,3]
            mesh=source_scene.geometry[key].copy()
            old=len(mesh.faces)
            for fid in bridges:
                poly=net[fid].geometry
                near=translate(poly,xoff=-offset[0],yoff=-offset[2])
                lo,hi=mesh.bounds[:,[0,2]]
                if not near.intersects(shapely.box(*lo,*hi)):continue
                w,n,e,s=poly.bounds
                x,z=np.meshgrid(np.arange(w,e,.05),np.arange(n,s,.05))
                ok=shapely.contains_xy(poly,x,z)
                xy=np.c_[x[ok],z[ok]]
                delta=read_heights(source,xy,{"water"})-read_heights(source,xy,{"wood"})
                good=delta[np.isfinite(delta)]
                if len(good) and good.max()>0:
                    drop=float(good.max()+.025)
                    mesh=displaced(mesh,near,drop,.15)
                    receipt.setdefault(fid,[]).append(dict(node=node,drop_m=drop))
            for target in (assembly,local):
                prim,=target.tree["meshes"][target.nodes[node]["mesh"]]["primitives"]
                normal=prim["attributes"].pop("NORMAL",None)
                set_mesh(target,node,mesh)
                if normal is not None:target._append_vec3(prim,"NORMAL",mesh.vertex_normals)
            tile["triangles"]+=len(mesh.faces)-old
            quality["triangles"]+=len(mesh.faces)-old
            quality["largest_mesh_triangles"]=max(quality["largest_mesh_triangles"],len(mesh.faces))
        local.write(out/tile["glb"])
        tile["sha256"]=digest(out/tile["glb"])
    assembly.write(out/"campus.glb")
    manifest.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    sources=json.loads((landscape/"sources.json").read_bytes())
    sources["localized_water"]=dict(source=digest(source/"campus.glb"),landscape=digest(landscape/"campus.glb"),program=digest(Path(__file__)),cuts=receipt)
    for name,obj in (("manifest",manifest),("quality",quality),("sources",sources)):write_json(out/(name+".json"),obj)
    verify(out)
    print(receipt)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","landscape","out"):parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
