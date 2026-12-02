"""Package a bounded single-node facade experiment in both the tile and assembled GLBs."""
import argparse
import json
import shutil
from pathlib import Path

import trimesh
from trial import RoofAssembly, set_mesh
from setback_trial import digest
from worldblox.export import MAX_TRIANGLES, write_json
from worldblox.verify import verify


def package(base, trial, output, feature):
    def read(name):
        return json.loads((base / (name+".json")).read_bytes())

    manifest = read("manifest")
    assert digest(base/"campus.glb")==manifest["assembly_sha256"]
    scene = trimesh.load_scene(trial/"campus.glb",process=False)
    node, = [n for n in scene.graph.nodes_geometry if "_"+feature+"_" in n and n.endswith("_building")]
    mesh = scene.geometry[scene.graph[node][1]]
    assert len(mesh.faces)<=MAX_TRIANGLES and mesh.is_volume
    row, = [t for t in manifest["tiles"] if node.startswith(t["id"]+"_")]
    tile = trimesh.load_scene(base/row["glb"],process=False)
    prior = tile.geometry[tile.graph[node][1]]
    delta = len(mesh.faces)-len(prior.faces)
    shutil.copytree(base,output,ignore=shutil.ignore_patterns("*.jpg","*.png","cameras.json"))
    for target in ("campus.glb",row["glb"]):
        raw = RoofAssembly((base/target).read_bytes())
        set_mesh(raw,node,mesh)
        raw.write(output/target)
    row.update(triangles=row["triangles"]+delta,sha256=digest(output/row["glb"]))
    manifest.update(assembly_sha256=digest(output/"campus.glb"),assembly_bytes=(output/"campus.glb").stat().st_size)
    sources=read("sources")
    if "upper_facade_trial" in sources:
        sources.setdefault("previous_upper_facade_trials",[]).append(sources["upper_facade_trial"])
    sources["upper_facade_trial"]=dict(node=node, base_sha256=digest(base/"campus.glb"),
        grade=json.loads((trial/"grade.json").read_bytes()), program_sha256=digest(Path(__file__).with_name("trial.py")),
        continuous_program_sha256=digest(Path(__file__).with_name("continuous.py")))
    if "planes" in sources["upper_facade_trial"]["grade"]:
        entry=sources["upper_facade_trial"]
        entry["program_sha256"]=digest(Path(__file__).with_name("bounded_trial.py"))
        entry["bounded_program_sha256"]=digest(Path(__file__).with_name("bounded.py"))
        if entry["grade"].get("layered"):
            entry["layered_program_sha256"]=digest(Path(__file__).with_name("layered.py"))
        if entry["grade"].get("ledges"):
            entry["ledge_program_sha256"]=digest(Path(__file__).with_name("ledges.py"))
        del entry["continuous_program_sha256"]
    if "recesses" in sources["upper_facade_trial"]["grade"]:
        entry=sources["upper_facade_trial"]
        entry["program_sha256"]=digest(Path(__file__).with_name("aperture_trial.py"))
        entry["apertures_program_sha256"]=digest(Path(__file__).with_name("apertures.py"))
        del entry["continuous_program_sha256"]
    quality=read("quality")
    quality["triangles"]+=delta
    quality["largest_mesh_triangles"]=max(quality["largest_mesh_triangles"],len(mesh.faces))
    for name,obj in (("manifest",manifest),("sources",sources),("quality",quality)):
        write_json(output/(name+".json"),obj)
    shutil.copyfile(trial/"cameras.json",output/"cameras.json")
    verify(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","trial","output"):p.add_argument(k,type=Path)
    p.add_argument("feature")
    a=p.parse_args()
    package(a.base,a.trial,a.output,a.feature)
