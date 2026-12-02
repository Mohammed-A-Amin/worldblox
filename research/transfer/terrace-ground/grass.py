"""Refit eligible grass solids to the serialized terrain faces without moving their outlines."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import shapely
import trimesh
from package import RoofAssembly,digest,replace_mesh
from worldblox.experiment import mesh_heights
from worldblox.export import MAX_TRIANGLES,write_json
from worldblox.mapdata import _draped
from worldblox.verify import verify


class ExportedTerrain:
    def __init__(self,mesh):
        self.mesh=mesh
        top=mesh.triangles[mesh.face_normals[:,1]>.0001]
        self.polygons=shapely.STRtree(shapely.polygons(top[:,:,[0,2]]))

    def height(self,xy):
        return mesh_heights(self.mesh,xy)


def outline(mesh):
    top=mesh.triangles[mesh.face_normals[:,1]>.0001]
    return shapely.union_all(shapely.polygons(top[:,:,[0,2]]),grid_size=.00001)


def run(original,base,out,vertices_only=False):
    m,q,sources=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    original_scene=trimesh.load_scene(original/"campus.glb",process=False)
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    origin=np.array(m["assembled_origin_east_up_south_m"])
    assembly=RoofAssembly((base/"campus.glb").read_bytes())
    rows={r["id"]:r for r in m["tiles"]}
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log"))
    reports=[];changes={}
    for trial in sources["wall_terrain_transfer"]["trial"]:
        tile=trial["tile"];node=tile+"_ground"
        if node not in sources["wall_terrain_transfer"]["patched_nodes"]:continue
        pose,key=scene.graph[node]
        center=np.array(trial["center"])-(origin+pose[:3,3])[[0,2]]
        patch=shapely.Point(center).buffer(6)
        terrain=ExportedTerrain(scene.geometry[key])
        old=original_scene.geometry[original_scene.graph[node][1]]
        row=rows[tile];path=out/row["glb"]
        for name in scene.graph.nodes_geometry:
            if not name.startswith(tile+"_grass_"):continue
            t,k=scene.graph[name];np.testing.assert_array_equal(t,pose)
            grass=scene.geometry[k].copy();grass.merge_vertices()
            pieces=[];modified=False
            for part in grass.split(only_watertight=False):
                pieces.append(part)
                lo,hi=part.bounds[:,[0,2]]
                if not patch.intersects(shapely.box(*lo,*hi)):continue
                shape=outline(part)
                region=patch.intersection(shape)
                if region.area<.01:continue
                # Check exported surfaces throughout the covered area, including triangle interiors.
                a,b,c,d=region.bounds
                x,z=np.meshgrid(np.arange(a+.063,c,.17),np.arange(b+.063,d,.17))
                xy=np.c_[x.ravel(),z.ravel()]
                xy=xy[shapely.intersects_xy(region,*xy.T)]
                if not len(xy):continue
                prior=mesh_heights(part,xy)-mesh_heights(old,xy)
                current=mesh_heights(part,xy)-terrain.height(xy)
                if np.max(abs(current-prior))<.025:continue
                relief=float(np.median(prior))
                if not (0<=relief<.1 and np.max(abs(prior-relief))<.02):continue
                if vertices_only:
                    fit=part.copy();xz=fit.vertices[:,[0,2]]
                    fit.vertices[:,1]+=terrain.height(xz)-mesh_heights(old,xz)
                else:
                    verts=part.vertices
                    heights=mesh_heights(part,verts[:,[0,2]])
                    thickness=float(np.nanmax(heights-verts[:,1]))
                    fit=_draped(shape,None,relief,thickness=thickness,terrain=terrain)
                    fit.visual.vertex_colors=part.visual.vertex_colors[np.zeros(len(fit.vertices),dtype=int)]
                if not fit.is_volume:raise ValueError(f"Invalid redraped grass {name}")
                delta=shape.symmetric_difference(outline(fit)).area
                if delta>.002:raise ValueError("Grass boundary changed")
                pieces[-1]=fit;modified=True
                after=mesh_heights(fit,xy)-terrain.height(xy)
                reports.append(dict(node=name,area_m2=shape.area,outline_change_m2=delta,checks=len(xy),
                                    prior_offset_m=relief,before_range_m=[current.min(),current.max()],
                                    after_range_m=[after.min(),after.max()]))
            if not modified:continue
            mesh=trimesh.util.concatenate(pieces)
            if len(mesh.faces)>MAX_TRIANGLES:raise ValueError("Grass exceeds import budget")
            raw=RoofAssembly(path.read_bytes())
            for target in (assembly,raw):replace_mesh(target,name,mesh)
            raw.write(path)
            diff=len(mesh.faces)-len(scene.geometry[k].faces)
            row.update(sha256=digest(path),triangles=row["triangles"]+diff)
            q["triangles"]+=diff;q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],len(mesh.faces))
            changes[name]=mesh
    assembly.write(out/"campus.glb")
    actual=trimesh.load_scene(out/"campus.glb",process=False)
    for name,mesh in changes.items():
        tile=name.split("_grass_")[0]
        packed=trimesh.load_scene(out/rows[tile]["glb"],process=False)
        for s in (packed,actual):
            other=s.geometry[s.graph[name][1]]
            np.testing.assert_allclose(other.vertices,mesh.vertices,atol=.00001,rtol=0)
            np.testing.assert_array_equal(other.faces,mesh.faces)
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    sources["redraped_grass"]=reports
    for name,obj in (("manifest",m),("sources",sources),("quality",q),("grass-grade",reports)):
        write_json(out/(name+".json"),obj)
    verify(out)
    print(reports)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("original","base","out"):p.add_argument(k,type=Path)
    p.add_argument("--vertices-only",action="store_true")
    run(**vars(p.parse_args()))
