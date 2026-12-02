"""Bind the full compiler's emitted canopy to the tested meshes and unchanged context."""

import argparse
import json
from pathlib import Path
from runpy import run_path

from worldblox.export import write_json

HERE = Path(__file__).resolve().parent
COMPARE = run_path(str(HERE.parent / "constrained-ground-fit/compose_receipt.py"))


def read(path):
    return json.loads(path.read_bytes())


def check(control, candidate, trial_file):
    before, after = [read(d / "manifest.json") for d in (control, candidate)]
    for field in (
        "bounds_wsen",
        "assembled_origin_east_up_south_m",
        "policy",
        "roof_fit",
        "terrain_fit_route_constraint",
    ):
        if before.get(field) != after.get(field):
            raise ValueError("Context mismatch: " + field)
    trial = read(trial_file)
    if trial["context_glb_sha256"] != before["assembly_sha256"]:
        raise ValueError("The trial used a different baseline")
    before_sizes, after_sizes = [
        {
            tuple(r["east_south_m"]): r["radius_m"]
            for r in read(d / "survey-canopy.json")["accepted"]
        }
        for d in (control, candidate)
    ]
    expected = dict(before_sizes)
    for change in trial["methods"]["observed"]["radius_changes"]:
        key = tuple(change["xz"])
        if expected.get(key) != change["old"]:
            raise ValueError("Unexpected baseline tree radius")
        expected[key] = change["new"]
    if expected != after_sizes:
        raise ValueError(
            "Compiled radii differ from the independent policy implementation"
        )
    signatures = [
        COMPARE["signatures"](folder / m["assembly"], m["assembly_sha256"])
        for folder, m in zip((control, candidate), (before, after))
    ]
    diff = COMPARE["changes"](*signatures)
    if diff["moved"] or any(
        "_foliage_" not in key and "_bark_" not in key
        for kind in ("added", "removed", "modified")
        for key in diff[kind]
    ):
        raise ValueError("A non-tree object changed")
    validators = read(candidate / "gltf-validation.json")
    if any(v["warnings"] or v["errors"] for v in validators):
        raise ValueError("Validation issue in full compiler export")
    return {
        "before": before["assembly_sha256"],
        "after": after["assembly_sha256"],
        "trial_matched_radii": len(expected),
        "mesh_changes": diff,
        "unchanged_nodes": len(signatures[0])
        - len(diff["removed"])
        - len(diff["modified"]),
        "gltf_files_without_warnings_or_errors": len(validators),
        "scene": read(candidate / "verification.json"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("control", "candidate", "trial", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    write_json(args.output, check(args.control, args.candidate, args.trial))
