"""Fit ordinary bench hardware to matched original seat faces in a frozen campus export."""
import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from package_hedges import RoofAssembly, append_mesh, digest
from worldblox.export import PALETTE,linear_colors,write_json
from worldblox.grid import Grid
from worldblox.mapdata import _bench_hardware,load_map
from worldblox.verify import verify


def run(base,out):
    m,q,src=[json.loads((base/(k+".json")).read_bytes()) for k in ("manifest","quality","sources")]
    grid=Grid(m["bounds_wsen"])
    _,sc,evidence=load_map(grid,Path(".cache/osm"))
    assert src["map"]["responses_sha256"]==evidence["responses_sha256"]
    fs=[f for f in sc.features if f.kind=="bench" and grid.polygon.covers(f.geometry)
        and (f.tags.get("backrest")=="yes" or f.tags.get("armrest")=="yes")]
    origin=np.array(m["assembled_origin_east_up_south_m"])
    scene=trimesh.load_scene(base/"campus.glb",process=False)
    seats=[]
    for name in scene.graph.nodes_geometry:
        if "_wood_" not in name:
            continue
        t,k=scene.graph[name]
        mesh=scene.geometry[k].copy()
        mesh.apply_transform(t)
        mask=(mesh.face_normals[:,1]>.999)&(abs(mesh.area_faces-1.55*.46/2)<.0002)
        seats.extend(mesh.triangles_center[mask]+origin)
    seats=np.array(seats)
    tree=cKDTree(seats[:,[0,2]])
    assembly=RoofAssembly((base/"campus.glb").read_bytes())
    shutil.copytree(base,out,ignore=shutil.ignore_patterns("*.png","*.jpg","*.log"))
    report=[]; cameras=[]; checks={}
    for tile,row in zip(grid.tiles(),m["tiles"],strict=True):
        pieces=[]
        probes=[]
        for f in fs:
            if not tile.polygon.contains(f.geometry):
                continue
            x,z=f.geometry.coords[0]
            pts=seats[tree.query_ball_point([x,z],.4)]
            if len(pts)!=2 or max(abs(pts.mean(0)[[0,2]]-[x,z]))>.005 or np.ptp(pts[:,1])>.005:
                continue
            ground=pts[:,1].mean()-.51
            try:
                a=math.radians(float(f.tags.get("direction",0)))
            except ValueError:
                a=0.
            pose=trimesh.transformations.rotation_matrix(-a,[0,1,0])
            pose[:3,3]=[x,ground,z]
            parts=[]
            for size,along,across,height in _bench_hardware(f.tags):
                b=trimesh.creation.box(extents=size)
                b.apply_translation([along,height,across]);b.apply_transform(pose)
                parts.append(b)
            mesh=trimesh.util.concatenate(parts)
            lo,hi=mesh.bounds[:,[0,2]]; x0,z0,x1,z1=tile.bounds
            if (lo<[x0,z0]).any() or (hi>[x1,z1]).any():
                continue
            pieces.append(mesh)
            report.append(dict(id=f.id,armrests=f.tags.get("armrest")=="yes",backrest=f.tags.get("backrest")=="yes"))
            for side in (-1,1):
                # Through the previously empty 5 cm gap and through the arm cap.
                for tag,pos in [('backrest',[.53*side,.535,.2]),('armrest',[.68*side,.70,0])]:
                    if f.tags.get(tag)=="yes":
                        probes.append((pose@[*pos,1])[:3])
            if f.tags.get("armrest")=="yes" and len(cameras)<2:
                eye=(pose@[1.4,1.6,-2.4,1])[:3]-origin
                cameras.append(dict(eye=eye.tolist(),target=([x,ground+.5,z]-origin).tolist()))
        if not pieces:
            continue
        mesh=trimesh.util.concatenate(pieces)
        offset=origin+row["translation_in_assembled_m"]
        mesh.apply_translation(-offset)
        mesh.visual.vertex_colors=linear_colors([[*PALETTE["metal"],255]])[0]
        node=tile.key+"_bench_hardware";path=out/row["glb"]
        raw=RoofAssembly(path.read_bytes())
        for target in (raw,assembly):
            append_mesh(target,node,mesh,tile.key+"_ground")
        raw.write(path)
        checks[node]=np.array(probes)-offset
        count=len(mesh.faces)
        row.update(sha256=digest(path),triangles=row["triangles"]+count,meshes=row["meshes"]+1)
        q["mesh_count"]+=1;q["triangles"]+=count
        q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],count)
    assembly.write(out/"campus.glb")
    final=trimesh.load_scene(out/"campus.glb",process=False)
    for node,p in checks.items():
        mesh=final.geometry[final.graph[node][1]]
        assert mesh.contains(p).all(),node
    m.update(assembly_sha256=digest(out/"campus.glb"),assembly_bytes=(out/"campus.glb").stat().st_size)
    summary=dict(eligible=len(fs),matched=len(report),backrests=sum(r["backrest"] for r in report),
                 armrest_pairs=sum(r["armrests"] for r in report),occupied_probes=sum(map(len,checks.values())))
    src["bench_hardware"]=dict(summary=summary,features=report,priors="Hardware shape, positions, material and dimensions are estimated.")
    for name,value in [('manifest',m),('quality',q),('sources',src),('cameras',cameras),('bench-hardware-grade',summary)]:
        write_json(out/(name+'.json'),value)
    verify(out)
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
