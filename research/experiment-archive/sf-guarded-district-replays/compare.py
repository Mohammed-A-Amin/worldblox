"""Compare the original production districts with the final guarded native replays."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

root = Path.cwd()
sys.path.insert(0, str(root / "research/transfer/san-francisco"))
sys.path.insert(0, str(root / "research/berkeley/accuracy-pilot"))
from benchmark_native import load_place
from detailed_city import write_json
from district_store import digest
from verify_district_store import verify_one

production = (root / "build/san-francisco-detailed").resolve()
replay = Path(__file__).resolve().parent
targets = ["x18_z18", "x9_z16", "x5_z11", "x14_z18", "x7_z14", "x6_z13", "x13_z18"]
inputs = ["worldblox/brick.py", "worldblox/roof_composition.py", "worldblox/export.py", "worldblox/build.py"]
plan = {x["id"]: x for x in json.loads((production / "selection.json").read_bytes())["districts"]}
frozen = json.loads((production / "source-snapshots.json").read_bytes())["districts"]


def json_at(path):
    return json.loads(path.read_bytes())


def changed(a, b):
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def place_summary(directory):
    with subprocess.Popen(["zstd", "-dcq", "--", directory / "place.rbxlx.zst"], stdout=subprocess.PIPE) as p:
        m, recipe, geo, images, runtime = load_place(p.stdout)
        if p.wait():
            raise ValueError(f"Invalid district place: {directory}")
    attrs = {}
    for chunk in m["meshes"]:
        key = chunk["key"]
        attrs[chunk["node"], chunk["chunk"]] = (
            hashlib.sha256(geo[key]).hexdigest(),
            {k: v for k, v in chunk.items() if k != "key"},
        )
    if len(attrs) != len(geo):
        raise ValueError(f"Duplicate chunk name or orphan geometry in {directory}")
    return attrs, m["triangles"], recipe, {k: hashlib.sha256(v).hexdigest() for k, v in images.items()}, runtime


def compare(key):
    original = production / "districts" / key
    candidate = replay / "districts" / key
    baseline_copy = replay / "originals" / key
    if baseline_copy.exists():
        original = baseline_copy
    old, new = [json_at(d / "district.json") for d in (original, candidate)]
    verification = verify_one(replay, plan[key], new, compiler_receipts=True, frozen_source=frozen[key])
    assert not verification["absent_nodes"] and not verification["unexpected_nodes"]
    record = {
        "id": key, "same_uncompressed_place":old["place_sha256"] == new["place_sha256"],
        "before": {k: old[k] for k in ("place_sha256", "archived_sha256","shape_triangles","facade_modules","openings")},
        "after": {k: new[k] for k in ("place_sha256","archived_sha256","shape_triangles","facade_modules","openings")},
        "compiler_receipts_and_frozen_sources_verified": True,
        "candidate_components": len(verification["components"]),
        "identical_files": {f: digest(original / f) == digest(candidate / f) for f in (
            "Generation evidence.json","cameras.json","sources.json","building-ids.json","place.rbxlx.zst.sources.json")},
        "changed_record_fields": changed(old,new),
    }
    old_evidence, new_evidence = [json_at(d / "Generation evidence.json") for d in (original, candidate)]
    record["changed_evidence_fields"] = changed(old_evidence,new_evidence)
    record["changed_tile_checks"] = changed(old_evidence["tile_checks"], new_evidence["tile_checks"])
    if not record["same_uncompressed_place"]:
        if not baseline_copy.exists():
            shutil.copytree(original, baseline_copy)
        assert digest(baseline_copy / "place.rbxlx.zst") == old["archived_sha256"]
        a, ta, oa, ia, ra = place_summary(baseline_copy)
        b, tb, ob, ib, rb = place_summary(candidate)
        changes = [name for name in sorted(a.keys() | b.keys()) if a.get(name) != b.get(name)]
        record["decoded_comparison"] = {"before_chunks": len(a), "after_chunks": len(b),
            "before_packed_triangles": ta, "after_packed_triangles": tb,
            "changed_chunks": len(changes), "mesh_names_affected": dict(Counter(name for name, _ in changes)),
            "changed_facade_recipe_fields": changed(oa,ob), "changed_image_keys": changed(ia,ib),
            "changed_runtime_fields": changed(ra,rb)}
        record["original_copy"] = str(baseline_copy.relative_to(replay))
    write_json(replay / "comparisons" / f"{key}.json",record)
    return record


if __name__ == "__main__":
    frozen_rule = json_at(replay/"frozen-rule.json")
    assert {f: digest(root / f) for f in inputs} == frozen_rule, "Guard code changed during replays"
    for key in targets:
        if not (replay / "comparisons" / f"{key}.json").exists() and (replay / "districts" / key / "district.json").is_file():
            r = compare(key)
            print(key, r["same_uncompressed_place"], r["changed_evidence_fields"], r.get("decoded_comparison",{}), flush=True)
    reports = [json_at(replay / "comparisons" / f"{k}.json") for k in targets if (replay / "comparisons" / f"{k}.json").exists()]
    write_json(replay/"before-after.json", {"targets": targets, "rule_sha256": frozen_rule,
        "production_method": "detailed_city.build_one; frozen bounds and sources; PYTHONHASHSEED=0 and 1 BLAS thread",
        "complete": len(reports)==len(targets), "completed": len(reports), "districts": reports})
