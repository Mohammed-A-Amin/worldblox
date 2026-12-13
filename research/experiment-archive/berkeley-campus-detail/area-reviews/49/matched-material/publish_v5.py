"""Stage one full verified campus copy with the audited Hearst material delta."""
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from benchmark_native import children_by_name, once
from inspect_native import HERE, ROOT
from patch_native import components, SOURCE_SHA
import xml.etree.ElementTree as ET


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def publish():
    source=ROOT.resolve()
    destination=source.with_name("ground-photo-campus-v5-verified")
    if destination.exists():
        raise FileExistsError(destination)
    source_place=once(source)
    rel=source_place.relative_to(source)
    proof=once(HERE/"proof-campus")
    canonical="Generation evidence.json"
    evidence=read(source/canonical)
    studio,=evidence["studio_places"]
    if digest(source_place)!=SOURCE_SHA or studio["sha256"]!=SOURCE_SHA or studio["path"]!=str(rel):
        raise ValueError("The published V4 source differs from the tested Hearst prototype")
    if digest(source/"Rebuilt/geometry/sources.json")!=evidence["source_manifest_sha256"]:
        raise ValueError("Unrelated compiler source checksum changed")
    receipt=read(HERE/"packed-material-receipt.json")
    separate=read(HERE/"independent-payload-audit.json")
    proof_hash=digest(proof)
    if proof_hash!=receipt["proof_place_sha256"] or not separate["position_and_normal_corners_identical"]:
        raise ValueError("The prototype and its native geometry proof disagree")
    nodes=components(ET.parse(proof))
    actual=json.loads(nodes["manifest"].find("Properties/string[@name='Value']").text)
    counts={"mesh_parts":len(actual["meshes"]),"triangles":sum(part["faces"] for part in actual["meshes"]),
            "material_images":len(actual["images"]),"procedural_modules":separate["unchanged_procedural_modules"]}
    if counts["procedural_modules"]!=evidence["facade_modules"] or counts["triangles"] != actual["triangles"]:
        raise ValueError("Actual protocol counts differ from the V4 place receipt")
    evidence["campus_refinement"]["hearst_mining_granite_material"]={
        "feature":"w24024353","target":receipt["target"],"donor":receipt["donor"],
        "granite_triangles":receipt["target_triangles"],"adopted_maps":receipt["adopted_maps"],
        "native_uv_phase_fit":receipt["native_phase_fit"],"shared_uv_origin_m":receipt["shared_uv_origin_east_up_south_m"],
        "unchanged_geometry_buffers":separate["other_geometry_buffers_identical"],
        "audit_file":"hearst-granite-material-audit.json","matched_render_file":"hearst-granite-comparison.png",
    }
    evidence["native_payload_counts"]=counts
    studio["sha256"]=proof_hash
    old=source_place.parent
    with TemporaryDirectory(prefix="."+destination.name+".",dir=source.parent) as scratch:
        staged=Path(scratch)/"campus"
        def skip_place(path,names):
            return [source_place.name] if Path(path)==old else []
        shutil.copytree(source,staged,ignore=skip_place)
        place=staged/rel
        shutil.copy2(proof,place)
        if digest(place)!=proof_hash:
            raise IOError("Material proof did not copy byte-for-byte")
        if list(staged.glob("Roblox Studio/**/*.rbxlx"))!=[place]:
            raise ValueError("The verified set must contain exactly one native Campus place")
        write(staged/canonical,evidence)
        write(place.parent/"conversion.json",{"place":rel.name,**actual})
        shutil.copy2(HERE/"hearst-matched-granite.png",staged/"hearst-granite-comparison.png")
        write(staged/"hearst-granite-material-audit.json",{
            **receipt,"prototype_place":str(destination/rel),"payload_audit":separate,"matched_render":read(HERE/"render-proof.json"),
            "native_payload_counts":counts})
        if destination.exists():
            raise FileExistsError(destination)
        staged.rename(destination)
    return {"campus":str(destination),"place":str(destination/rel),"place_sha256":proof_hash,
            "canonical_evidence_sha256":digest(destination/canonical),"native_payload_counts":counts}


if __name__=="__main__":
    print(json.dumps(publish(),indent=2))
