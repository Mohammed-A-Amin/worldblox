"""Install qualifying terrain patches and retain matched walking cameras and grades."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import trimesh
from package import RoofAssembly,digest,replace_mesh
from worldblox.export import MAX_TRIANGLES,write_json
from worldblox.experiment import mesh_heights
from worldblox.verify import verify


def run(base,trial,out):
    grade=json.loads((trial/"grade.json").read_bytes())
    m,q,src=[json.loads((base/(k+".json")).read_bytes()) for k in ('manifest','quality','sources')]
    rows={r['id']:r for r in m['tiles']}
    shutil.copytree(base,out,ignore=shutil.ignore_patterns('*.png','*.jpg','*.log'))
    assembly=RoofAssembly((base/'campus.glb').read_bytes())
    origin=np.array(m["assembled_origin_east_up_south_m"])
    accepted={};cameras=[]
    # Rank camera examples by the original construction discrepancy, before older-flight grading.
    for record in sorted(grade,key=lambda r:-r['primary_selection_m']):
        tile=record["tile"]
        mesh=next(iter(trimesh.load_scene(trial/(tile+".glb"),process=False).geometry.values()))
        if not mesh.is_volume or len(mesh.faces)>MAX_TRIANGLES or record["path_max_m"]>.02:continue
        row=rows[tile];path=out/row["glb"];node=tile+"_ground"
        raw=RoofAssembly(path.read_bytes())
        for target in (raw,assembly):
            replace_mesh(target,node,mesh)
        raw.write(path)
        count=record["extra_faces"]
        row.update(sha256=digest(path),triangles=row["triangles"]+count)
        q["triangles"]+=count;q["largest_mesh_triangles"]=max(q["largest_mesh_triangles"],len(mesh.faces))
        accepted[node]=mesh
        if len(cameras)<2:
            off=np.array(row["translation_in_assembled_m"])
            target=np.array(record["center"])-origin[[0,2]]-off[[0,2]]
            points=np.array([target,target+[3,-4]])
            h=mesh_heights(mesh,points)
            cameras.append(dict(way=record['way'],target=([*points[0,:1],h[0]+.45,points[0,1]]+off).tolist(),
                                eye=([*points[1,:1],h[1]+1.6,points[1,1]]+off).tolist()))
    assembly.write(out/'campus.glb')
    actual=trimesh.load_scene(out/'campus.glb',process=False)
    for name,mesh in accepted.items():
        row=rows[name.removesuffix('_ground')]
        pack=trimesh.load_scene(out/row['glb'],process=False)
        for s in (actual,pack):
            part=s.geometry[s.graph[name][1]]
            np.testing.assert_array_equal(part.vertices,mesh.vertices)
            np.testing.assert_array_equal(part.faces,mesh.faces)
            np.testing.assert_allclose(part.visual.uv,mesh.visual.uv,atol=1e-6)
    m.update(assembly_sha256=digest(out/'campus.glb'),assembly_bytes=(out/'campus.glb').stat().st_size)
    src["wall_terrain_transfer"]=dict(trial=grade,patched_nodes=list(accepted),
        selection="Largest construction-flight wall-transect discrepancy per eligible tile; existing circulation triangles frozen")
    for k,obj in [('manifest',m),('quality',q),('sources',src),('cameras',cameras)]:
        write_json(out/(k+'.json'),obj)
    verify(out)
    print(len(accepted),"tiles checked")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','trial','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
