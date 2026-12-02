"""Prove a derived GLB still contains the original placed South Hall, then bind it to campus review."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from runpy import run_path

import numpy as np

from worldblox.export import write_json

GLB = run_path(
    str(Path(__file__).resolve().parents[1] / "south-hall/place_in_campus.py")
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signatures(file, expected):
    asset = GLB["read_glb"](file, expected)
    # The shared signature reader supports flat attributed mesh nodes, a matrix or a translation.
    for node in asset[0]["nodes"]:
        if set(node) - {"name", "mesh", "matrix", "translation"}:
            raise ValueError(
                f"Unsupported transform, hierarchy or node extension at {node['name']}"
            )
    # The fingerprint reader resolves the encoded image payload. This project uses the default glTF sampler.
    if (
        asset[0].get("samplers")
        or asset[0].get("skins")
        or asset[0].get("animations")
        or asset[0].get("extensionsUsed")
    ):
        raise ValueError(
            "Expected the flat static, core glTF format of the verified campus"
        )
    return GLB["scene_signatures"](asset)


def changes(before, after):
    common = before.keys() & after.keys()
    return {
        "added": sorted(after.keys() - before.keys()),
        "removed": sorted(before.keys() - after.keys()),
        "modified": sorted(n for n in common if before[n][0] != after[n][0]),
        "moved": sorted(
            n for n in common if not np.array_equal(before[n][1], after[n][1])
        ),
    }


def compose_placement(
    build,
    landmark,
    parent,
    placement,
    candidate,
    scope,
    validator,
    *,
    operation,
    derivation=None,
):
    """scope gives exact allowed node names by added/removed/modified/moved; never include protected landmark names."""
    build, landmark, parent, placement, candidate = map(
        Path, (build, landmark, parent, placement, candidate)
    )
    previous = json.loads(placement.read_bytes())
    base_manifest = json.loads((build / "manifest.json").read_bytes())
    hall_manifest = json.loads((landmark / "manifest.json").read_bytes())
    fid = previous["feature_id"]
    if (
        fid != GLB["SOURCE_FEATURE"]
        or hall_manifest["assembly_sha256"] != GLB["LANDMARK"]
    ):
        raise ValueError("Unrecognized landmark definition or standalone revision")
    if (
        base_manifest["assembly_sha256"] != previous["campus_source_sha256"]
        or hall_manifest["assembly_sha256"] != previous["landmark_source_sha256"]
    ):
        raise ValueError("Parent receipt and source manifests disagree")
    if any(
        base_manifest[k] != hall_manifest[k]
        for k in ("axes", "bounds_wsen", "meters_per_stud")
    ):
        raise ValueError("Landmark coordinate system differs from campus")
    campus = signatures(
        build / base_manifest["assembly"], previous["campus_source_sha256"]
    )
    hall = signatures(
        landmark / hall_manifest["assembly"], previous["landmark_source_sha256"]
    )
    old = signatures(parent, previous["output_sha256"])
    final_digest = digest(candidate)
    new = signatures(candidate, final_digest)
    records = [r for r in base_manifest["features"] if r["id"] == fid]
    if len(records) != 1:
        raise ValueError("The source feature must have a single owner")
    prefix = f"{records[0]['owner']}_{fid}_"
    removed = sorted(n for n in campus if n.startswith(prefix))
    shift = (
        np.asarray(hall_manifest["origin_east_up_south_m"])
        - base_manifest["assembled_origin_east_up_south_m"]
    )
    if (
        len(hall) != 58
        or previous["inserted_nodes"] != sorted(hall)
        or previous["removed_old_nodes"] != removed
        or not np.array_equal(previous["translated_east_up_south_m"], shift)
    ):
        raise ValueError(
            "Placement inventory or georeferenced translation differs from the original input models"
        )
    canonical = {n: rec for n, rec in campus.items() if n not in removed}
    for n, (mesh, pose) in hall.items():
        target = pose.copy()
        target[:3, 3] += shift
        if n in canonical or any(
            n not in value
            or value[n][0] != mesh
            or not np.array_equal(value[n][1], target)
            for value in (old, new)
        ):
            raise ValueError(
                f"Standalone landmark fingerprint or placement differs for {n}"
            )
        canonical[n] = mesh, target
    parent_delta = changes(canonical, old)
    if parent_delta != previous.get(
        "canonical_changes", {key: [] for key in parent_delta}
    ):
        raise ValueError(
            "Independent comparison to the placed source models disagrees with the parent receipt"
        )
    delta = changes(old, new)
    if set(scope) - set(delta):
        raise ValueError("Unexpected scope category")
    allowed = {key: sorted(set(scope.get(key, []))) for key in delta}
    for key, names in delta.items():
        if set(allowed[key]) & set(hall) or not set(names) <= set(allowed[key]):
            raise ValueError(
                f"{key} exceeds the declared operation scope or permits a landmark edit: {sorted(set(names) - set(allowed[key]))[:6]}"
            )
    if derivation:
        record = json.loads(Path(derivation).read_bytes())
        if (
            record.get("source_sha256") != previous["output_sha256"]
            or record.get("assembly_sha256") != final_digest
        ):
            raise ValueError(
                "Derivation receipt does not match the actual parent and derived assets"
            )
    quality = subprocess.run(
        ["node", "-e", GLB["VALIDATE"], str(Path(validator).resolve()), str(candidate)],
        capture_output=True,
        text=True,
        check=True,
    )
    return {
        "campus_source_sha256": previous["campus_source_sha256"],
        "landmark_source_sha256": previous["landmark_source_sha256"],
        "output_sha256": final_digest,
        "feature_id": fid,
        "source_node_count": len(campus),
        "output_node_count": len(new),
        "inserted_nodes": sorted(hall),
        "removed_old_nodes": removed,
        "translated_east_up_south_m": shift.tolist(),
        "preserved_nodes": sum(
            n in new
            and campus[n][0] == new[n][0]
            and np.array_equal(campus[n][1], new[n][1])
            for n in campus
            if n not in removed
        ),
        "verified_standalone_landmark_nodes": len(hall),
        "verified_parent_input_sha256": previous["output_sha256"],
        "parent_receipt_sha256": digest(placement),
        "operation": operation,
        "permitted_changes": allowed,
        "observed_changes": delta,
        "canonical_changes": changes(canonical, new),
        "derivation_receipt_sha256": digest(derivation) if derivation else None,
        "khronos_gltf_validator": json.loads(quality.stdout),
        "verification": "Reopened base, standalone landmark, parent and candidate. Verified source hashes, recursively compared encoded buffers and material references, checked positional matrices, bounded the difference to the declared node scope, and ran the Khronos validator on the candidate.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("landmark", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("placement", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--validator-module", type=Path, required=True)
    p.add_argument("--operation", required=True)
    p.add_argument("--derivation-receipt", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--terrain-only", action="store_true")
    g.add_argument(
        "--scope",
        type=Path,
        help="JSON object with allowed added, removed, modified and moved node-name lists",
    )
    a = p.parse_args()
    if a.output.suffix.lower() != ".json" or a.output.resolve() in {
        x.resolve()
        for x in (
            a.placement,
            a.parent,
            a.candidate,
            a.scope,
            a.derivation_receipt,
            a.build / "manifest.json",
            a.landmark / "manifest.json",
        )
        if x
    }:
        p.error("Choose a separate .json receipt destination")
    if a.terrain_only:
        tiles = json.loads((a.build / "manifest.json").read_bytes())["tiles"]
        scope = {"modified": [t["id"] + "_ground" for t in tiles]}
    else:
        scope = json.loads(a.scope.read_bytes())
    out = compose_placement(
        a.build,
        a.landmark,
        a.parent,
        a.placement,
        a.candidate,
        scope,
        a.validator_module,
        operation=a.operation,
        derivation=a.derivation_receipt,
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.output, out)


if __name__ == "__main__":
    main()
