"""Time and replay the unchanged complete-shell rule in Berkeley and Oakland."""

import ast
import hashlib
import inspect
import platform
import time
from pathlib import Path

import preview
import shell_grade
import shell_trial
from points import HERE, digest

from worldblox.campus_building_grade import independent_roof_grade
from worldblox.export import write_json

ROOT = Path("build/eave-edges")
OAKLAND = Path("build/circulation-refinement/oakland-rigid-transfer/original")
EXPECTED_FUNCTIONS = {
    "shell_geometry": "64f691c4120cb4467ee2e980e3905712acb90cd56d98a867cbb96fe7cf0ab5d4",
    "correction": "04f4391ae232d5b7d85df1d024e003751b6182fee804d685d92fe15351516f05",
    "apply": "5c1f23ecc5aaca4631cb6b2538378863461f4a23c56984a1be34ef2025a77fee",
}
BERKELEY_HASH = "972fe2e0d68da41fefd997baac05018de522efc408ea75df1f48090f47db94e3"


def verify_rule():
    for name, fingerprint in EXPECTED_FUNCTIONS.items():
        tree = ast.parse(inspect.getsource(getattr(shell_trial, name))).body[0]
        assert (
            hashlib.sha256(
                ast.dump(tree, include_attributes=False)
                .replace(", type_params=[]", "")
                .encode()
            ).hexdigest()
            == fingerprint
        )
    assert (
        digest(HERE / "shell-protocol.md")
        == "5c844faabc85c21d48d8f6353ffd05cab3c1476783e3fa5d23568550e67f7678"
    )


def paths(area, repeat):
    region = shell_trial.REGION if area == "berkeley" else OAKLAND
    base = shell_trial.BASE if area == "berkeley" else region / "campus.glb"
    placement = shell_trial.PLACEMENT if area == "berkeley" else None
    crop = ROOT / area
    output = crop / "g05" / str(repeat)
    return {
        "region": region,
        "base": base,
        "placement": placement,
        "crop": crop,
        "output": output,
    }


def timed(label, timings, fn, *args, **kwargs):
    start = time.process_time()
    wall = time.perf_counter()
    result = fn(*args, **kwargs)
    timings[label] = {
        "process_cpu_s": time.process_time() - start,
        "wall_s": time.perf_counter() - wall,
    }
    return result


def compact(area, folder):
    full = shell_trial.load(folder / "paired.json")
    generation = full["construction"]
    fs = generation["features"]
    metrics = full["all"]
    geometry = full["assembly"]
    source = shell_trial.load(ROOT / area / "edges.json")
    gate = generation["wall_corner_gates"]
    return {
        "input_sha256": generation["input_sha256"],
        "output_sha256": generation["candidate_sha256"],
        "patch_sha256": generation["construction_patch_sha256"],
        "all": metrics,
        "primary": source["flights"]["primary_lidar"],
        "older": full["evaluated_flight"],
        "ordinary_edges": len(gate),
        "both_corners_primary_supported_in_frozen_strips": sum(
            v["both_ends_covered"] for v in gate
        ),
        "affected_parents": sum(v["route"] == "update_interior" for v in fs),
        "changed_distinct_roof_vertices": sum(
            v.get("changed_distinct_roof_vertices", 0) for v in fs
        ),
        "wall_or_bottom_vertices_preserved": sum(
            v["geometry"]["wall_or_bottom_vertices_locked"] for v in full["features"]
        ),
        "unaffected_primitive_assets": geometry["geometry_assets"]
        - geometry["changed_shell_assets"],
        "preserved_materials": geometry["material_resources_preserved"],
        "preserved_images": geometry["texture_image_resources_preserved"],
        "local_overrides": 0,
        "paid_calls": 0,
    }


def oakland_reference(region):
    """Read the acquisition pair pinned by the original high-density Oakland build."""
    adapter = shell_trial.helper(
        "oakland_evidence", HERE.parents[1] / "transfer/oakland-roofs/replay.py"
    )
    _, survey, _, _, cases, sources = adapter.load_inputs(
        region, Path(".cache"), evaluation=True
    )
    # load_inputs verifies compressed-node, raster, imagery, original GLB and OSM hashes.
    survey.provenance = sources["survey"]
    review = {
        "assembly_sha256": adapter.ASSEMBLY_HASH,
        "source_osm_response_hashes": sources["map"]["responses_sha256"],
        "primary_lidar_snapshot_sha256": survey.provenance["primary_lidar"][
            "snapshot_manifest_sha256"
        ],
        "earlier_lidar_snapshot_sha256": survey.provenance["evaluation_only_lidar"][
            "snapshot_manifest_sha256"
        ],
        "vegetation_mask_imagery_sha256": survey.provenance["naip"]["sha256"],
        "features": [
            {
                "id": f["id"],
                "independent_roof": independent_roof_grade(mesh, poly, survey),
            }
            for f, poly, mesh in cases
        ],
    }
    return review, survey


def run():
    verify_rule()
    names = ("berkeley", "oakland")
    timings = []
    digests = {}
    for repeat in (1, 2):
        timing = {area: {} for area in names}
        for area in names:
            config = paths(area, repeat)
            crop, out = config["crop"], config["output"]
            patch_dir = out / "patches"
            timed(
                "raw_profiles_to_roof_patches",
                timing[area],
                preview.construct,
                crop,
                patch_dir,
            )
            timed(
                "complete_shell_construction",
                timing[area],
                shell_trial.construct,
                **config,
                patch_dir=patch_dir,
            )
            candidate = digest(out / "candidate.glb")
            if area == "berkeley":
                assert candidate == BERKELEY_HASH
            assert digest(patch_dir / "source_with_zero_fallback.glb") == digest(
                crop / "roof-preview/source_with_zero_fallback.glb"
            )
            print("sealed", repeat, area, candidate, flush=True)
        for area in names:
            config = paths(area, repeat)
            out = config["output"]
            survey = None
            if area == "oakland":
                review = out / "original-grade.json"
                ref, survey = timed(
                    "reconstruct_original_review",
                    timing[area],
                    oakland_reference,
                    config["region"],
                )
                write_json(review, ref)
            else:
                review = config["base"].parent / "review/buildings.json"
            report = out / "paired.json"
            timed(
                "physical_audit_and_held_out_grading",
                timing[area],
                shell_grade.grade,
                **config,
                baseline_review=review,
                report=report,
                tails=True,
                survey=survey,
            )
            stamp = {
                file: digest(out / file)
                for file in (
                    "candidate.glb",
                    "construction.json",
                    "paired.json",
                    "patches/run.json",
                )
            }
            if repeat == 1:
                digests[area] = stamp
            else:
                assert digests[area] == stamp
            print("graded", repeat, area, stamp["paired.json"], flush=True)
        timings.append(timing)
    report = {
        "protocol_sha256": digest(HERE / "transfer-protocol.md"),
        "original_rule_function_sha256": EXPECTED_FUNCTIONS,
        "per_repeat_checksums_identical": digests,
        "os": platform.platform(),
        "machine": platform.machine(),
        "clock": "process_time and perf_counter, sequential, warm cache, Python process excludes shell startup",
        "timings": timings,
        "regions": {a: compact(a, paths(a, 1)["output"]) for a in names},
    }
    write_json(HERE / "shell-transfer.json", report)
    oak = shell_trial.load(paths("oakland", 1)["output"] / "paired.json")
    write_json(HERE / "oakland-shell.json", oak)


if __name__ == "__main__":
    run()
