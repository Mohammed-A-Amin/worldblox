"""Fit roof interpolation settings on one construction survey and its mapped buildings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from . import buildings, policy
from .buildings import DEFAULT_POLICY, prepare_building
from .experiment import Case, _sample_cases, _spatial_mask, evaluate_policy
from .grid import BERKELEY, Grid
from .mapdata import load_map
from .policy import program_of, read_program
from .survey import PRIMARY, Survey, _cached_scan, _fill_ground

FROZEN = Path(policy.__file__).parent / "data/policies/roof-v1.json"
MIN_GAIN_M = 0.01
GUARD_M = 2.0
CLUSTER_M = 120
BOOTSTRAPS = 4096


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _generator_digest():
    return _digest(
        {
            filename.name: hashlib.sha256(filename.read_bytes()).hexdigest()
            for filename in (Path(buildings.__file__), Path(policy.__file__))
        }
    )


class ConstructionScan:
    """Only ground and surface are exposed. No imagery or second flight enters construction."""

    _sample = Survey._sample
    ground = Survey.ground
    surface = Survey.surface

    def __init__(self, grid, cache, dataset):
        ground, self._surface, info = _cached_scan(
            grid, Path(cache) / "survey", dataset
        )
        self._ground = _fill_ground(ground)
        self.provenance = {
            "primary_lidar": {
                k: info[k]
                for k in ("dataset", "ept", "raster_sha256", "surface_estimator")
            }
            | {"snapshot_manifest_sha256": _digest(info["raw_sha256"])}
        }


class _GeometryOnly:
    def __init__(self, survey):
        self.ground = survey.ground
        self.surface = survey.surface


def _scope(grid, provenance):
    src = provenance.get("primary_lidar") or {}
    if not all(
        src.get(k) for k in ("dataset", "snapshot_manifest_sha256", "raster_sha256")
    ):
        raise ValueError(
            "A calibration profile requires an identified construction flight and raster"
        )
    return {
        "bounds_wgs84": list(grid.bounds),
        "dataset": src["dataset"],
        "snapshot_manifest_sha256": src["snapshot_manifest_sha256"],
        "raster_sha256": src["raster_sha256"],
        "generator_sha256": _generator_digest(),
    }


def validate_scope(program, grid, provenance):
    """Call before applying any JSON program; portable baseline programs have no scope."""
    if "region_scope" in program and program["region_scope"] != _scope(
        grid, provenance
    ):
        raise ValueError(
            "Local roof settings require the calibrated bounds, flight, raster and generator"
        )


def _split_cases(grid, survey, features, limits):
    east_cut = 0.6 * grid.width
    pools = [[], []]
    for fid, footprint, tags in features:
        if (
            not isinstance(footprint, Polygon)
            or not footprint.is_valid
            or footprint.area < 120
            or not grid.polygon.covers(footprint)
            or "building:part" in tags
            or tags.get("building") in {"roof", "carport"}
        ):
            continue
        west, _, east, _ = footprint.bounds
        if east <= east_cut - 5:
            pools[0].append((str(fid), footprint, tags))
        elif west >= east_cut + 5:
            pools[1].append((str(fid), footprint, tags))

    # Map loaders can split one source object into several disjoint polygons.
    def source_id(fid):
        return fid.split(":")[0].split(".")[0]

    source_ids = [{source_id(row[0]) for row in pool} for pool in pools]
    shared = source_ids[0] & source_ids[1]
    pools = [[row for row in pool if source_id(row[0]) not in shared] for pool in pools]
    scan = _GeometryOnly(survey)
    groups, spatial_keys = [], {}
    for pool, limit in zip(pools, limits, strict=True):
        cases = []
        for fid, poly, tags in _sample_cases(pool, limit):
            building = prepare_building(poly, tags, scan)
            samples = building.samples
            train = _spatial_mask(samples.xy)
            targets = ~train
            if train.sum() < 18 or targets.sum() < 12:
                continue
            # Exclude neighbouring fit sites too. Each single-flight 1 m return cell can
            # contribute to at most one side even when the footprints/rasters are off-grid.
            distance, _ = cKDTree(samples.xy[targets]).query(samples.xy[train])
            train[train] = distance > GUARD_M
            if train.sum() < 18:
                continue
            cases.append(
                Case(
                    fid,
                    building,
                    train,
                    samples.xy[targets],
                    samples.surface[targets],
                    "construction flight, withheld 5 m patches",
                    None,
                )
            )
            xy = poly.centroid.coords[0]
            spatial_keys[fid] = [int(axis // CLUSTER_M) for axis in xy]
        groups.append(cases)
    if any(len(cases) < 2 for cases in groups):
        raise ValueError(
            "Insufficient geographically separated buildings with held-out observations"
        )
    return groups, spatial_keys


def _programs():
    """Fixed candidate family. No proposal, including its budget, depends on validation."""
    # Low neighbour counts preserve steps. A broader local plane can extrapolate pitches
    # across holes. Vary only 2021-observable parameters; NDVI thresholds stay frozen.
    for neighbors in (3, 6, 12):
        for power, blend in ((1.5, 0.0), (2.5, 0.0), (1.5, 0.75), (2.5, 0.75)):
            key = f"roof-n{neighbors}-p{power}-b{blend}"
            program = program_of(DEFAULT_POLICY)
            program["name"] = key
            program["base"].update(
                neighbors=neighbors, distance_power=power, plane_blend=blend
            )
            yield program


def _loss(row):
    if row["median_abs_m"] is None:
        raise ValueError("Missing building roof intersections")
    return row["median_abs_m"] + 0.35 * row["p90_abs_m"]


def _summary(detail):
    return {k: v for k, v in detail.items() if k != "per_building"} | {
        "building_balanced_loss_m": float(
            np.mean([_loss(r) for r in detail["per_building"]])
        ),
    }


def _coverage_gate(base, candidate):
    reference = {r["feature_id"]: r for r in base["per_building"]}
    measured = {r["feature_id"]: r for r in candidate["per_building"]}
    if (
        reference.keys() != measured.keys()
        or base["triangles"] != candidate["triangles"]
    ):
        raise ValueError("Policy comparison needs identical buildings and mesh budgets")
    for fid, row in measured.items():
        if row["samples"] != reference[fid]["samples"]:
            raise ValueError("Policy comparison needs identical target budgets")
    return all(
        r["coverage"] >= reference[fid]["coverage"] for fid, r in measured.items()
    )


def _comparison(base, candidate, spatial_keys):
    coverage_ok = _coverage_gate(base, candidate)
    measured = {r["feature_id"]: r for r in candidate["per_building"]}
    deltas = {}
    for row in base["per_building"]:
        fid = row["feature_id"]
        cell = tuple(spatial_keys[fid])
        deltas.setdefault(cell, []).append(_loss(measured[fid]) - _loss(row))
    groups = [deltas[c] for c in sorted(deltas)]
    # Whole 120 m cells, sampled with replacement. Include every building in each
    # resampled cell to retain the original building-balanced objective and correlation.
    n = np.array([len(a) for a in groups])
    sums = np.array([sum(a) for a in groups])
    draws = np.random.default_rng(180).integers(len(n), size=(BOOTSTRAPS, len(n)))
    differences = sums[draws].sum(axis=1) / n[draws].sum(axis=1)
    interval = np.quantile(differences, [0.025, 0.975]).tolist()
    delta = float(sums.sum() / n.sum())
    return {
        "loss_delta_m": delta,
        "paired_spatial_bootstrap_95pct_m": interval,
        "spatial_clusters": len(groups),
        "coverage_no_regression_each_building": coverage_ok,
        "pooled_p90_delta_m": candidate["p90_abs_m"] - base["p90_abs_m"],
        "passes": bool(
            coverage_ok
            and len(groups) >= 6
            and n.sum() >= 12
            and delta <= -MIN_GAIN_M
            and interval[1] < 0
            and candidate["p90_abs_m"] <= base["p90_abs_m"]
        ),
    }


def _case_records(cases, clusters):
    return [
        {
            "feature_id": c.feature_id,
            "cluster": clusters[c.feature_id],
            "fit_sites": int(c.train_mask.sum()),
            "withheld_sites": len(c.targets_z),
            "guard_discarded_sites": len(c.train_mask)
            - int(c.train_mask.sum())
            - len(c.targets_z),
        }
        for c in cases
    ]


def calibrate_region(grid, survey, features, *, map_digest, limits=(48, 36)):
    """Return the profile and standard policy program; survey must declare its primary flight."""
    if len(limits) != 2 or min(limits) < 2:
        raise ValueError(
            "Require positive development and validation budgets of at least two buildings"
        )
    scope = _scope(grid, survey.provenance)
    (dev, validation), clusters = _split_cases(grid, survey, features, limits)
    controls = [program_of(DEFAULT_POLICY), json.loads(FROZEN.read_text())]
    candidates = list(_programs())
    dev_scores = {}
    for raw in controls + candidates:
        dev_scores[raw["name"]] = evaluate_policy(dev, read_program(raw), detail=True)
    frozen = controls[1]["name"]
    admissible = [
        p
        for p in candidates
        if all(
            _coverage_gate(dev_scores[c["name"]], dev_scores[p["name"]])
            for c in controls
        )
    ]
    # Report the best observed alternative even if every candidate loses coverage.
    # The promotion gate independently checks coverage on every building and split.
    winner = min(
        admissible or candidates,
        key=lambda p: (
            _summary(dev_scores[p["name"]])["building_balanced_loss_m"],
            p["name"],
        ),
    )
    chosen = winner["name"]
    validation_scores = {
        p["name"]: evaluate_policy(validation, read_program(p), detail=True)
        for p in (*controls, winner)
    }
    checks = {
        split: {
            p["name"]: _comparison(scores[p["name"]], scores[chosen], clusters)
            for p in controls
        }
        for split, scores in (
            ("development", dev_scores),
            ("validation", validation_scores),
        )
    }
    promote = all(
        test["passes"] for by_control in checks.values() for test in by_control.values()
    )
    deployed = (winner | {"region_scope": scope}) if promote else controls[1]
    profile = {
        "schema_version": 1,
        "scope": scope,
        "map_snapshot_sha256": map_digest,
        "primary_observation": survey.provenance["primary_lidar"],
        "calibration_code_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "frozen_control_sha256": _digest(controls[1]),
        "candidate_programs": candidates,
        "protocol": {
            "target": "construction-flight top surface within a mapped building envelope; envelopes can be residual polygons after OSM part resolution and returns can include vegetation",
            "input_channels": [
                "construction flight ground",
                "construction flight surface",
                "mapped geometry and tags",
            ],
            "split": "complete footprints west/east of 60% projected width, 5 m clearance on both sides; area-stratified by footprint",
            "relative_cut_east_m": 0.6 * grid.width,
            "eligible_area_min_m2": 120,
            "limits_before_patch_support_filter": list(limits),
            "patch_selection": "5 m spatial hash masks approximately one-quarter of observed roof sites",
            "nearest_fit_site_guard_m": GUARD_M,
            "geographic_uncertainty_cell_m": CLUSTER_M,
            "bootstrap_draws": BOOTSTRAPS,
            "loss_m": "mean across buildings of median absolute error plus 0.35 times P90 absolute error",
            "search": "12 predeclared settings, identical footprints, fit masks, target sites and triangle budgets; only the development winner is compared with the two controls on validation",
            "promotion": "both controls on both splits: at least 12 buildings and 6 clusters, at least 1 cm loss improvement, paired cluster-bootstrap upper 95% bound below zero, no pooled P90 or per-building coverage regression",
            "limitations": "Same-acquisition height interpolation. No independent flight, facade, roof-material or tree discrimination claim. Operational image-based canopy masking is outside this measurement. The released control was already trained on this campus.",
        },
        "development": {
            "cases": _case_records(dev, clusters),
            "scores": {k: _summary(v) for k, v in dev_scores.items()},
        },
        "validation": {
            "cases": _case_records(validation, clusters),
            "scores": {k: _summary(v) for k, v in validation_scores.items()},
            "per_building": {
                k: v["per_building"] for k, v in validation_scores.items()
            },
        },
        "development_winner": winner,
        "decision": {
            "promoted": promote,
            "comparisons": checks,
            "deployed": chosen if promote else frozen,
        },
        "deployment_program": deployed,
    }
    return profile, deployed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bounds", nargs=4, type=float, default=BERKELEY, metavar=("W", "S", "E", "N")
    )
    parser.add_argument(
        "--dataset",
        default=PRIMARY,
        help="Public USGS EPT dataset aligned to the requested extent",
    )
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    grid = Grid(args.bounds)
    survey = ConstructionScan(grid, args.cache / "worldblox", args.dataset)
    features, _, source = load_map(grid, args.cache / "osm")
    profile, deployed = calibrate_region(
        grid, survey, features, map_digest=_digest(source["responses_sha256"])
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, value in (("profile.json", profile), ("policy.json", deployed)):
        (args.output / filename).write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    print(json.dumps(profile["decision"], sort_keys=True))


if __name__ == "__main__":
    main()
