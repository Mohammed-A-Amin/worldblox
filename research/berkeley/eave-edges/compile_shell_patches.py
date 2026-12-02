"""Compose the G04 height rule with a generated region, preserving its assembly and tiles."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from points import HERE, digest
from shell_grade import grade, inspect_streams
from shell_transfer import verify_rule
from shell_trial import construct, helper, load, primitive, stream

from worldblox.campus_building_grade import grade_campus
from worldblox.export import write_json
from worldblox.verify import verify

REPO = HERE.parents[2]
WRITER = helper(
    "attribute_writer", HERE.parent / "roof-residuals/assembly.py"
).RoofAssembly
FINGERPRINT = helper(
    "physical_signatures", HERE.parent / "constrained-ground-fit/compose_receipt.py"
).signatures


def patch_tile(original, target, names, old_assembly, new_assembly):
    if not names:
        shutil.copyfile(original, target)
        return
    local = WRITER(original.read_bytes())
    for name in names:
        out = primitive(local, name)
        before = primitive(old_assembly, name)["attributes"]
        after = primitive(new_assembly, name)["attributes"]
        assert before.keys() == after.keys() == out["attributes"].keys()
        for field in ("POSITION", "NORMAL"):
            if field not in after or before[field] == after[field]:
                continue
            assert np.array_equal(
                stream(local, out["attributes"][field]),
                stream(old_assembly, before[field]),
            )
            local._append_vec3(out, field, stream(new_assembly, after[field]))
    local.write(target)
    inspect_streams(original, target, set(names))


def compose(source, crop, stage, validator):
    verify_rule()
    manifest = load(source / "manifest.json")
    original = source / manifest["assembly"]
    assert digest(original) == manifest["assembly_sha256"]
    scans = load(source / "sources.json")
    edges = load(crop / "edges.json")
    assert edges["map"] == scans["map"]["responses_sha256"]
    for k in ("primary_lidar", "evaluation_only_lidar"):
        assert (
            scans["survey"][k]["snapshot_manifest_sha256"]
            == edges["flights"][k]["snapshot_manifest_sha256"]
        )
    assert all(t["sha256"] == digest(source / t["glb"]) for t in manifest["tiles"])
    common = {
        "base": original,
        "region": source,
        "placement": None,
        "crop": crop,
        "output": stage,
    }
    construct(**common)
    run = load(stage / "construction.json")
    changed = {
        r["shell_node"] for r in run["features"] if r["route"] == "update_interior"
    }
    base = WRITER(original.read_bytes())
    assembly = WRITER((stage / "candidate.glb").read_bytes())
    stages = stage / "roof-edge"
    stages.mkdir()
    original_review = stages / "original-grade.json"
    write_json(original_review, grade_campus(source, Path(".cache")))
    grade(
        **common,
        baseline_review=original_review,
        report=stages / "paired.json",
        tails=True,
    )
    # Original source fits remain part of the immutable generation provenance.
    for name in (
        "sources.json",
        "quality.json",
        "place_tiles.luau",
        "survey-canopy.json",
        "scale-28m.glb",
    ):
        path = source / name
        if path.exists():
            shutil.copyfile(path, stage / name)
    shutil.copytree(source / "terrain", stage / "terrain")
    (stage / "tiles").mkdir()
    (stage / "candidate.glb").rename(stage / manifest["assembly"])
    (stage / "construction.json").rename(stages / "construction.json")
    (stage / "run.json").unlink()  # The helper addresses the pre-composition filename.
    changed_tiles = []
    all_names = set()
    mesh_signatures = FINGERPRINT(stage / manifest["assembly"], run["candidate_sha256"])
    for tile in manifest["tiles"]:
        original_tile = source / tile["glb"]
        target = stage / tile["glb"]
        signature = FINGERPRINT(original_tile, tile["sha256"])
        node_names = set(signature)
        assert not node_names & all_names
        all_names.update(node_names)
        modified = sorted(node_names & changed)
        patch_tile(original_tile, target, modified, base, assembly)
        new_digest = digest(target)
        updated = FINGERPRINT(target, new_digest)
        assert set(updated) == node_names
        assert all(updated[n][0] == mesh_signatures[n][0] for n in node_names)
        assert all(np.array_equal(signature[n][1], updated[n][1]) for n in node_names)
        assert {n for n in node_names if signature[n][0] != updated[n][0]} == set(
            modified
        )
        if modified:
            changed_tiles.append(tile["id"])
        else:
            assert tile["sha256"] == new_digest
        tile["sha256"] = new_digest
    assert all_names == set(mesh_signatures) and changed <= all_names
    manifest["assembly_sha256"] = run["candidate_sha256"]
    manifest["assembly_bytes"] = (stage / manifest["assembly"]).stat().st_size
    manifest["roof_edge_height"] = {
        "method": "bounded construction-flight roof strip height fit",
        "parent_assembly_sha256": run["input_sha256"],
        "construction_receipt": "roof-edge/construction.json",
        "pairs_in_earlier_flight": "roof-edge/paired.json",
        "changed_shells": len(changed),
    }
    write_json(stage / "manifest.json", manifest)
    qa = verify(stage)
    subprocess.run(
        ["node", str(REPO / "scripts/validate_gltf.cjs"), str(stage), str(validator)],
        check=True,
    )
    reports = load(stage / "gltf-validation.json")
    if len(reports) != len(manifest["tiles"]) + 2 or any(
        r["warnings"] or r["errors"] for r in reports
    ):
        raise ValueError("Incomplete or flagged Khronos validation")
    before = (
        load(source / "verification.json")
        if (source / "verification.json").exists()
        else None
    )
    if before and before != qa:
        raise ValueError(
            "Changes to existing assembly scale, mesh, topology or seam checks"
        )
    paired = load(stages / "paired.json")
    summary = {
        "source_assembly_sha256": run["input_sha256"],
        "source_manifest_sha256": digest(source / "manifest.json"),
        "combined_assembly_sha256": run["candidate_sha256"],
        "manifest_sha256": digest(stage / "manifest.json"),
        "frozen_patch_sha256": run["construction_patch_sha256"],
        "files_validated": len(reports),
        "changed_tiles": changed_tiles,
        "tiles_checked": len(manifest["tiles"]),
        "nodes_checked_in_tiles_and_assembly": len(all_names),
        "changed_shells": len(changed),
        "unchanged_shell_or_environment_assets": len(all_names) - len(changed),
        "changed_distinct_vertices": sum(
            r.get("changed_distinct_roof_vertices", 0) for r in run["features"]
        ),
        "source_stage_attributes": paired["assembly"],
        "held_out": paired["all"],
        "by_zone": paired["by_zone"],
        "verification": qa,
    }
    write_json(stages / "composition.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--crop", type=Path, required=True)
    p.add_argument("--validator", type=Path, required=True)
    args = p.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    if out.exists():
        receipt = load(out / "roof-edge/composition.json")
        if (
            digest(source / "manifest.json") != receipt["source_manifest_sha256"]
            or digest(out / "manifest.json") != receipt["manifest_sha256"]
            or digest(out / "campus.glb") != receipt["combined_assembly_sha256"]
            or digest(args.crop / "roof-preview/source_with_zero_fallback.glb")
            != receipt["frozen_patch_sha256"]
        ):
            raise ValueError("Existing output belongs to a different or changed build")
        verify(out)
        print(out / "campus.glb")
        return
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(
        dir=out.parent, prefix=".roof-edge-build-"
    ) as temp:
        stage = Path(temp) / "release"
        compose(source, args.crop, stage, args.validator.resolve())
        os.rename(stage, out)
    print(out / "campus.glb")


if __name__ == "__main__":
    main()
