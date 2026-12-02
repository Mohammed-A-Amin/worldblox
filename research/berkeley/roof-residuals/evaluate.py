"""Fit delivered roof geometry to the primary survey and audit it against a different flight."""

import argparse
import json
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
from io import BytesIO
from math import ceil
from pathlib import Path

import numpy as np
import shapely
import trimesh
from assembly import RoofAssembly

from worldblox.buildings import _lattice
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.roof_fit import fit_mesh
from worldblox.street_review import verified_file
from worldblox.survey import prepare_survey

REGION = Path("build/berkeley-groundcover-canopy")
GRADES = Path("build/berkeley-release-review/buildings.json")
ROUTES = Path("research/berkeley/refinement-routing/results.json")
CANDIDATES = ("baseline", "robust_fit")
FAILURE = 2.0


def screen(survey, xy):
    red = np.asarray(survey.color(*xy.T)[:, 0], dtype=float)
    nir = np.asarray(survey.nir(*xy.T), dtype=float)
    return (red + nir > 0) & ((nir - red) / np.maximum(red + nir, 1) < 0.28)


def observation_stats(values):
    return {
        "n": len(values),
        "median_signed_m": float(np.median(values)) if len(values) else None,
        "median_absolute_m": float(np.median(abs(values))) if len(values) else None,
        "p90_absolute_m": float(np.quantile(abs(values), 0.9)) if len(values) else None,
    }


def epoch_check(primary, reference, screened, total):
    """Route date disagreements without using any generated mesh or its score."""
    paired = screened & np.isfinite(primary) & np.isfinite(reference)
    delta = primary[paired] - reference[paired]
    # The whole footprint is the denominator. Missing or screened-out sites do not vote.
    over = int((abs(delta) > 1.2).sum())
    if len(delta) < 20 or len(delta) < total * 0.5:
        status = "insufficient_paired_coverage"
    elif over >= total * 0.5:
        status = "review_reference_date"
    else:
        status = "no_majority_epoch_conflict"
    return {
        "status": status,
        "possible_sites": total,
        "paired_screened_sites": len(delta),
        "over_1_2m": over,
        "fraction_of_footprint": over / total if total else None,
    }


def audit(mesh, candidate, poly, survey, grade):
    # This stage alone reads earlier-flight pixels. Use the original published probe sites.
    raw = grade["independent_roof"]
    if "lattice_spacing_m" not in raw:
        return {"epoch": {"status": "insufficient_ground_or_sites"}}
    xy = _lattice(poly, raw["lattice_spacing_m"])
    screened_xy = shapely.contains_xy(poly.buffer(-1), *xy.T) & screen(survey, xy)
    epoch = epoch_check(
        survey.surface(*xy.T),
        survey.reference_surface(*xy.T) - raw["older_minus_primary_ground_m"],
        screened_xy,
        len(xy),
    )
    xy = xy[screened_xy]
    old = survey.reference_surface(*xy.T) - raw["older_minus_primary_ground_m"]
    new = survey.surface(*xy.T)
    ground = survey.ground(*xy.T)
    base = mesh_heights(mesh, xy)
    fitted = mesh_heights(candidate, xy)
    # Horizontal coordinates are fixed; every previously hit surface must remain hit.
    if not np.array_equal(np.isfinite(fitted), np.isfinite(base)):
        raise ValueError("Candidate altered roof observation coverage")
    same_xy = np.isfinite(new) & np.isfinite(old) & np.isfinite(base)
    paired = same_xy & (old > ground + 1.4)
    gradeable = (old > ground + 1.4) & np.isfinite(base)
    out = {
        "epoch": epoch,
        "baseline": observation_stats((base - old)[gradeable]),
        "robust_fit": observation_stats((fitted - old)[gradeable]),
        "old_to_new_on_old_grade_sites": observation_stats((new - old)[paired]),
        "mesh_minus_new_on_old_grade_sites": observation_stats((base - new)[paired]),
        "all_paired_screened_sites": int(same_xy.sum()),
        "old_elevated_fraction": float((old[same_xy] > ground[same_xy] + 1.4).mean())
        if same_xy.any()
        else None,
        "new_elevated_fraction": float((new[same_xy] > ground[same_xy] + 1.4).mean())
        if same_xy.any()
        else None,
        "old_to_new_all_paired_sites": observation_stats((new - old)[same_xy]),
    }
    delta = (new - old)[same_xy]
    out["fraction_over_2m_same_direction"] = (
        max(float((delta > 2).mean()), float((delta < -2).mean()))
        if len(delta)
        else None
    )
    screened = raw.get("screened", {})
    if out["baseline"]["n"] != screened.get("mesh_hits", 0):
        raise ValueError(f"{grade['id']}: screened probe count mismatch")
    if (
        out["baseline"]["n"]
        and abs(out["baseline"]["p90_absolute_m"] - screened["p90_absolute_m"]) > 1e-7
    ):
        raise ValueError(f"{grade['id']}: screened error mismatch")
    return out


def collect(output=None, fit_case=None):
    manifest = json.loads((REGION / "manifest.json").read_bytes())
    placement = json.loads((REGION / "with-south-hall.json").read_bytes())
    grades = json.loads(GRADES.read_bytes())
    routing = json.loads(ROUTES.read_bytes())
    digest = grades["assembly_sha256"]
    if not (digest == routing["assembly_sha256"] == placement["output_sha256"]):
        raise ValueError("Mismatched geometry inputs")
    actual = verified_file(REGION / "with-south-hall.glb", digest)
    scene = trimesh.load(BytesIO(actual), file_type="glb", force="scene", process=False)
    writer = RoofAssembly(actual) if output else None
    grouped = feature_nodes(scene, manifest["features"], placement)
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    features, _, osm = load_map(grid, Path(".cache/osm"))
    if osm["responses_sha256"] != grades["source_osm_response_hashes"]:
        raise ValueError("OSM source mismatch")
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    for key, check in (
        ("primary_lidar", "primary_lidar_snapshot_sha256"),
        ("evaluation_only_lidar", "earlier_lidar_snapshot_sha256"),
    ):
        if survey.provenance[key]["snapshot_manifest_sha256"] != grades[check]:
            raise ValueError(f"Survey mismatch: {key}")
    if survey.provenance["naip"]["sha256"] != grades["vegetation_mask_imagery_sha256"]:
        raise ValueError("Imagery source mismatch")
    polygons = {i: poly.intersection(grid.polygon) for i, poly, _ in features}
    by_id = {r["id"]: r for r in grades["features"]}
    out = []
    for route in routing["features"]:
        i = route["id"]
        if i == placement["feature_id"]:
            continue
        names = [n for n in grouped[i] if n.endswith("_building")]
        auxiliary = [n for n in grouped[i] if n not in names]
        if not names:
            raise ValueError(f"No standard shell nodes for {i}")
        mesh = _world_mesh(scene, names, origin)
        poly = polygons[i]
        # One 2021 DSM site per square metre. Cap the largest footprints at ~8k sites.
        xy = _lattice(poly, max(1, np.sqrt(poly.area / 8000)))
        valid = shapely.contains_xy(poly.buffer(-1), *xy.T) & screen(survey, xy)
        primary = survey.surface(*xy.T)
        valid &= np.isfinite(primary) & (primary > survey.ground(*xy.T) + 1.4)
        if fit_case is None:
            candidate, state = fit_mesh(mesh, xy[valid], primary[valid])
        else:
            candidate, state = fit_case(i, mesh, xy[valid], primary[valid], origin)
        vert_delta = candidate.vertices[:, 1] - mesh.vertices[:, 1]
        head = 0
        for name in names:
            transform, geom = scene.graph[name]
            if not np.array_equal(transform[:3, :3], np.eye(3)):
                raise ValueError(f"Expected a translated survey mesh for {name}")
            source = scene.geometry[geom]
            values = vert_delta[head : head + len(source.vertices)]
            heights = source.vertices[:, 1]
            # Inherit the generator's 0.4 m clearance without lifting existing low vertices.
            floor = heights.min()
            lower_bound = np.minimum(heights, floor + 0.4) - heights
            values[:] = np.maximum(values, lower_bound)
            if writer:
                writer.replace(name, source, values)
            # Round-trip at the actual local float32 position precision used by GLB.
            candidate.vertices[head : head + len(source.vertices), 1] = (
                (source.vertices[:, 1] + values).astype(np.float32).astype(float)
                + transform[1, 3]
                + origin[1]
            )
            head += len(source.vertices)
        state["max_shift_m"] = float(abs(vert_delta).max())
        _, distinct = np.unique(mesh.vertices, axis=0, return_index=True)
        state["changed_vertices_fraction"] = float(
            (abs(vert_delta[distinct]) > 0.01).mean()
        )
        if head != len(candidate.vertices):
            raise ValueError("Shell concatenation mismatch")
        if auxiliary:
            extra = _world_mesh(scene, auxiliary, origin)
            mesh = trimesh.util.concatenate((mesh, extra))
            candidate = trimesh.util.concatenate((candidate, extra))
        out.append(
            {
                "id": i,
                "split": route["split"],
                "relief_m": route["relief_m"],
                "triangles": len(mesh.faces),
                "owner_tile": by_id[i]["owner_tile"],
                **state,
                "comparison": audit(mesh, candidate, poly, survey, by_id[i]),
            }
        )
    if writer:
        output.parent.mkdir(exist_ok=True, parents=True)
        writer.write(output)
    return out, digest


def routing_metrics(rows, dev):
    # Terminal tied percentile uses relief and then stable IDs; neither chooses winners by label.
    train_relief = sorted(r["relief_m"] for r in dev)
    train_fit = sorted(
        r["primary_p90_m"] for r in dev if r["primary_p90_m"] is not None
    )
    scores = {}
    for r in rows:
        relief = bisect_right(train_relief, r["relief_m"]) / len(train_relief)
        v = r["primary_p90_m"]
        fit = bisect_right(train_fit, v) / len(train_fit) if v is not None else relief
        scores[r["id"]] = {
            "relief": relief,
            "primary_fit": fit,
            "mean": (relief + fit) / 2,
        }
    result = {}
    for signal in ("relief", "primary_fit", "mean"):
        order = sorted(rows, key=lambda r: (-scores[r["id"]][signal], r["id"]))
        selected = order[: ceil(len(rows) / 4)]

        def failed(row):
            comp = row["comparison"].get("baseline")
            return (
                comp is not None
                and comp["n"] >= 20
                and comp["p90_absolute_m"] > FAILURE
            )

        observed_ranks = [index for index, row in enumerate(order, 1) if failed(row)]
        result[signal] = {
            "known_discrepancy_ranks": observed_ranks,
            "features": len(rows),
            "queue_size": len(selected),
            "found": sum(failed(r) for r in selected),
            "all_failures": sum(failed(r) for r in rows),
            "unknown_queued": sum(
                r["comparison"].get("baseline", {}).get("n", 0) < 20 for r in selected
            ),
        }
    return result


def summarize(rows, dev):
    measured = [
        r for r in rows if r["comparison"].get("baseline", {}).get("n", 0) >= 20
    ]
    out = {}
    for name in CANDIDATES:
        median = np.array(
            [r["comparison"][name]["median_absolute_m"] for r in measured]
        )
        tail = np.array([r["comparison"][name]["p90_absolute_m"] for r in measured])
        out[name] = {
            "measured_buildings": len(median),
            "reference_sites": sum(r["comparison"][name]["n"] for r in measured),
            "mean_building_p90_m": float(np.mean(tail)),
            "median_building_p90_m": float(np.median(tail)),
            "mean_building_median_m": float(np.mean(median)),
            "p90_over_2m_count": int((tail > FAILURE).sum()),
        }
    base = np.array([r["comparison"]["baseline"]["p90_absolute_m"] for r in measured])
    fit = np.array([r["comparison"]["robust_fit"]["p90_absolute_m"] for r in measured])
    # Resample 2x2 tile blocks, retaining each block's buildings as a unit.
    # Within a replicate, each building again contributes equally to the mean.
    block_stats = {}
    for row, d in zip(measured, fit - base, strict=True):
        tile_row, tile_col = row["owner_tile"].split("_")
        block = (int(tile_row[1:]) // 2, int(tile_col[1:]) // 2)
        total, count = block_stats.get(block, (0, 0))
        block_stats[block] = total + d, count + 1
    blocks = np.array([block_stats[k] for k in sorted(block_stats)])
    rng = np.random.default_rng(2319)
    draws = rng.integers(0, len(blocks), size=(10000, len(blocks)))
    grouped = blocks[draws].sum(axis=1)
    interval = np.quantile(grouped[:, 0] / grouped[:, 1], [0.025, 0.975])
    out["paired_p90"] = {
        "two_by_two_tile_blocks": len(blocks),
        "cluster_bootstrap_95pct_mean_p90_delta_m": interval.tolist(),
        "better_over_0.05m": int((fit < base - 0.05).sum()),
        "worse_over_0.05m": int((fit > base + 0.05).sum()),
        "improved_below_failure_threshold": int(
            ((fit <= FAILURE) & (base > FAILURE)).sum()
        ),
        "new_above_failure_threshold": int(((fit > FAILURE) & (base <= FAILURE)).sum()),
    }
    counts = Counter(r["comparison"]["epoch"]["status"] for r in rows)
    flagged = [
        r for r in rows if r["comparison"]["epoch"]["status"] == "review_reference_date"
    ]
    retained = [
        r
        for r in measured
        if r["comparison"]["epoch"]["status"] == "no_majority_epoch_conflict"
    ]
    out["epoch_audit"] = {
        "status_counts": dict(counts),
        "reference_date_queue": [r["id"] for r in flagged],
        "directly_comparable_measured_buildings": len(retained),
        "directly_comparable_mean_building_p90_m": {
            name: float(
                np.mean([r["comparison"][name]["p90_absolute_m"] for r in retained])
            )
            for name in CANDIDATES
        },
        "directly_comparable_failures": {
            name: sum(
                r["comparison"][name]["p90_absolute_m"] > FAILURE for r in retained
            )
            for name in CANDIDATES
        },
    }
    out["routing"] = routing_metrics(rows, dev)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assembly-output", type=Path, help="Optional separate candidate GLB"
    )
    args = parser.parse_args()
    if (
        args.assembly_output
        and args.assembly_output.resolve().parent == REGION.resolve()
    ):
        raise ValueError(
            "Write research assemblies outside the existing regional build"
        )
    rows, digest = collect(args.assembly_output)
    dev = [r for r in rows if r["split"] == "development"]
    groups = {
        s: summarize([r for r in rows if r["split"] == s], dev)
        for s in ("development", "evaluation", "buffer")
    }
    result = {
        "assembly_sha256": digest,
        "grades_sha256": sha256(GRADES.read_bytes()).hexdigest(),
        "split_receipt_sha256": sha256(ROUTES.read_bytes()).hexdigest(),
        "groups": groups,
        "features": rows,
    }
    args.output.write_text(
        json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
