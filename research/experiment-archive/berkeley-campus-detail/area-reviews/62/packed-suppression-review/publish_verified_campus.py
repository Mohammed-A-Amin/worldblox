"""Stage a complete local campus directory with the validated Davis append."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from benchmark_native import load_place
from native_davis_west import NODE, STOCK, append_davis_west


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def write(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")


def verify_unchanged(source,patched):
    before,old_modules,old_blobs,old_images,old_runtime=load_place(source)
    after,new_modules,new_blobs,new_images,new_runtime=load_place(patched)
    added=after["meshes"][-1]
    if added["node"]!=NODE or after["meshes"][:-1] != before["meshes"]:
        raise ValueError("Campus geometry changed beyond adding the one approved Davis mesh")
    if set(new_blobs)-set(old_blobs)!={added["key"]} or any(new_blobs[key]!=blob for key,blob in old_blobs.items()):
        raise ValueError("Unrelated campus geometry bytes changed")
    if old_images!=new_images or old_runtime!=new_runtime:
        raise ValueError("Unrelated campus material images or Studio scripts changed")
    expected=[module for module in old_modules["modules"] if module["id"] not in STOCK]
    if new_modules["modules"]!=expected or any(old_modules[key]!=new_modules[key] for key in ("views","kits")):
        raise ValueError("Unrelated campus placement or launcher camera data changed")
    return after,new_modules,{"identical_native_geometry_blobs":len(old_blobs),
                              "identical_material_images":len(old_images),"identical_runtime_groups":len(old_runtime)}


def publish(source,destination,asset):
    source=source.resolve()
    destination=destination.resolve()
    if destination.exists() or destination.parent!=source.parent:
        raise FileExistsError("Choose a new verified folder next to the existing campus")
    canonical="Generation evidence.json"
    evidence=json.loads((source/canonical).read_bytes())
    reference,=evidence["studio_places"]
    relative=Path(reference["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Expected a native place below the campus source directory")
    from_place=source/relative
    if digest(from_place)!=reference["sha256"]:
        raise ValueError("Canonical source place checksum does not match the completed campus")
    manifest_file="Rebuilt/geometry/sources.json"
    if digest(source/manifest_file)!=evidence["source_manifest_sha256"]:
        raise ValueError("Canonical compiler source checksum changed")
    if "davis_west_projection" in evidence["campus_refinement"]:
        raise ValueError("Davis is already present in canonical source evidence")

    with TemporaryDirectory(prefix="."+destination.name+".",dir=destination.parent) as tmp:
        staged=Path(tmp)/"campus"
        def skip_source(directory,names):
            return [from_place.name] if Path(directory)==from_place.parent else []
        shutil.copytree(source,staged,ignore=skip_source)
        into_place=staged/relative
        result=append_davis_west(from_place,into_place,asset)
        packed,recipe,unchanged=verify_unchanged(from_place,into_place)
        result.update(unchanged,patched_place=str(destination/relative))
        reference["sha256"]=digest(into_place)
        evidence["campus_refinement"]["davis_west_projection"]=result
        evidence["photographed_building_overrides"]+=1
        evidence["facade_modules"]=len(recipe["modules"])
        evidence["window_modules_by_kit"]=dict(Counter(
            p["kit"] for p in recipe["modules"] if p["id"].startswith("facade-")
            and p["kit"] not in {"Entry","Storefront"}))
        write(staged/canonical,evidence)
        write(into_place.parent/"conversion.json",{"place":relative.name,**packed})
        write(staged/"davis-west-audit.json",result)
        readme=staged/"Berkeley map and lidar build.md"
        if readme.is_file():
            text=readme.read_text()
            text=re.sub(r"[0-9][0-9,]*(?= supported facade modules)",f"{len(recipe['modules']):,}",text)
            readme.write_text(text)
        if list(staged.glob("Roblox Studio/**/*.rbxlx"))!=[into_place]:
            raise ValueError("The verified campus should contain exactly one native place")
        if destination.exists():
            raise FileExistsError(destination)
        staged.rename(destination)
    return {"campus":str(destination),"place":str(destination/relative),"sha256":reference["sha256"],
            "generation_evidence_sha256":digest(destination/canonical),"retained_facade_modules":len(recipe["modules"]),
            "davis_twelve_triangle_proof":result}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","destination","asset"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(publish(args.source,args.destination,args.asset),indent=2))
