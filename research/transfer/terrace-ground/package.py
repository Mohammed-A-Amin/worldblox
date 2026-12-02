"""Integrate the surveyed terrain and reseat the two affected benches in the full campus."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import trimesh
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.verify import verify
sys.path.append(str(Path(__file__).resolve().parents[2]/"berkeley/wall-observability"))
from setback_trial import RoofAssembly,digest,set_mesh


def replace_mesh(raw,name,mesh):
    prim,=raw.tree["meshes"][raw.nodes[name]["mesh"]]["primitives"]
    normal=prim["attributes"].pop("NORMAL",None)
    uv=prim["attributes"].pop("TEXCOORD_0",None)
    if uv is not None:prim["attributes"]["COLOR_0"]=0
    work=mesh.copy()
    if uv is not None:work.visual=trimesh.visual.ColorVisuals(mesh=work)
    set_mesh(raw,name,work)
    if uv is not None:
        prim["attributes"].pop("COLOR_0")
        coords=mesh.visual.uv.copy();coords[:,1]=1-coords[:,1]
        raw._append_vec3(prim,"TEXCOORD_0",coords)
        raw.tree["accessors"][prim["attributes"]["TEXCOORD_0"]]["type"]="VEC2"
    if normal is not None:raw._append_vec3(prim,"NORMAL",mesh.vertex_normals)


def run(base,experiment,contacts,out):
    grade=json.loads((experiment/"grade.json").read_bytes())
    records=[r for r in json.loads(contacts.read_bytes()) if r["ids"][0] in grade["ids"]]
    m,q,src=[json.loads((base/(name+".json")).read_bytes()) for name in ("manifest","quality","sources")]
    x,z=records[0]["xy"]
    tile,=[r for r in m["tiles"] if r["bounds_east_south_m"][0]<x<r["bounds_east_south_m"][2]
           and r["bounds_east_south_m"][1]<z<r["bounds_east_south_m"][3]]
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    land=tile["id"]+"_ground"
    original=scene.geometry[scene.graph[land][1]]
    terrain=next(iter(trimesh.load_scene(experiment/"terrain.glb",process=False).geometry.values()))
    if not terrain.is_volume: raise ValueError("Terrace terrain is open")
    changes={land:terrain}
    offset=np.array(m["assembled_origin_east_up_south_m"])+scene.graph[land][0][:3,3]
    foot_data=[]
    cameras=[]
    for seat in records:
        xy=np.array(seat["xy"])-offset[[0,2]]
        old_base=seat["top"]-.51-offset[1]
        feet=np.array(seat["feet"])[:,-1]-offset[[0,2]]
        floors=mesh_heights(terrain,feet)
        delta=floors.mean()-old_base
        moved={}
        for mat,count in [('metal',16),('wood',8)]:
            names=[n for n in scene.graph.nodes_geometry if n.startswith(tile["id"]+"_"+mat+"_")]
            total=0
            for n in names:
                mesh=changes.get(n,scene.geometry[scene.graph[n][1]]).copy()
                vertices=mesh.vertices.copy()
                assert seat["angle"]==0
                use=np.all(abs(vertices[:,[0,2]]-xy)<[.78,.24],axis=1)&(vertices[:,1]>=old_base-.002)&(vertices[:,1]<old_base+.512)
                if not use.any():continue
                total+=int(use.sum())
                low=use&(abs(vertices[:,1]-old_base)<.002)
                vertices[use,1]+=delta
                if low.any():
                    vertices[low,1]=mesh_heights(terrain,vertices[low][:,[0,2]])-.002
                mesh.vertices=vertices;changes[n]=mesh
            if total!=count:raise ValueError(f"Ambiguous {mat} components {seat['ids']}: {total}")
            moved[mat]=total
        foot_data.append(dict(id=seat["ids"][0],seat_shift_m=float(delta),vertices=moved))
        eye=xy+[1.1,-2.5]
        ground=mesh_heights(terrain,np.array([eye]))[0]
        translation=scene.graph[land][0][:3,3]
        cameras.append(dict(eye=([eye[0],ground+1.55,eye[1]]+translation).tolist(),
                            target=([xy[0],floors.mean()+.40,xy[1]]+translation).tolist()))
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log"))
    for path in (out/tile["glb"],out/"campus.glb"):
        raw=RoofAssembly(path.read_bytes())
        for name,mesh in changes.items():
            replace_mesh(raw,name,mesh)
        raw.write(path)
        loaded=trimesh.load_scene(path,process=False)
        for name,mesh in changes.items():
            actual=loaded.geometry[loaded.graph[name][1]]
            np.testing.assert_allclose(actual.vertices,mesh.vertices,rtol=0,atol=.00001)
        assert loaded.geometry[loaded.graph[land][1]].is_volume
    extra=len(terrain.faces)-len(original.faces)
    tile.update(sha256=digest(out/tile["glb"]),triangles=tile["triangles"]+extra)
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    q["triangles"]+=extra;q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],len(terrain.faces))
    src["terrace_ground"]=dict(grade=grade,bench_adjustments=foot_data)
    for name,obj in [('manifest',m),('sources',src),('quality',q),('cameras',cameras),('terrace-grade',grade)]:
        write_json(out/(name+'.json'),obj)
    verify(out)
    print(foot_data,extra)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("base","experiment","contacts","out"):p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
