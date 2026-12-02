"""Select development-only cases for proposing shared generation rules."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import shapely

from .export import write_json

ROOF_LIMIT_M = 2.0
GROUND_LIMIT_M = 0.5
MIN_HITS = 20

ACTIONS = {
    "roof_epoch_or_geometry": "Check the construction and reference acquisition dates, vegetation, and local registration before changing a shared roof rule.",
    "terrain_elevation": "Compare exported terrain with independent ground elevations and verify datum and acquisition dates.",
    "terrain_missing": "Trace missing terrain triangles and verify coverage at tile boundaries.",
    "groundcover_buried": "Compare underlying terrain triangles with the ground-cover surface.",
    "groundcover_missing": "Check mapped coverage, clipping and material assignment.",
    "water_buried": "Inspect mapped channel, water surface and terrain heights together.",
    "water_missing": "Check whether mapped water footprints have exported water geometry.",
    "canopy_missing_proxy": "Check the construction flight and season for canopy supported by the earlier tall-green proxy.",
    "canopy_outside_proxy": "Check visibility, season and the construction flight before moving or removing any canopy.",
}
for route in ("road", "steps", "bridge"):
    ACTIONS[f"{route}_buried"] = {
        "road": "Compare the road or path surface with the terrain triangle it crosses.",
        "steps": "Compare the tread elevation and landing transitions with the finer terrain survey.",
        "bridge": "Check deck and abutment heights against a survey that distinguishes the deck from the ground.",
    }[route]
    ACTIONS[f"{route}_material_missing"] = (
        "Check mapped route coverage and expected material in the exported mesh."
    )


def build_packets(cases):
    packets = []
    diagnostics = {}
    for mechanism, items in sorted(cases.items()):
        failed = sorted(
            (r for r in items if r["failed"]), key=lambda r: (r["value"], r["id"])
        )
        passed = [r for r in items if not r["failed"]]
        diagnostics[mechanism] = {
            "measured_cases": len(items),
            "flagged_cases": len(failed),
        }
        if not failed:
            continue
        hard = failed[-1]
        center = median(r["value"] for r in failed)
        typical = (
            min(failed[:-1], key=lambda r: (abs(center - r["value"]), r["id"]))
            if len(failed) > 1
            else hard
        )
        control = (
            min(passed, key=lambda r: (abs(r["samples"] - hard["samples"]), r["id"]))
            if passed
            else None
        )
        packets.append(
            {
                "mechanism": mechanism,
                "value_unit": "p90_absolute_m"
                if mechanism in {"roof_epoch_or_geometry", "terrain_elevation"}
                else "fraction",
                "evidence": (
                    "independent_survey_proxy"
                    if mechanism in {"roof_epoch_or_geometry", "terrain_elevation"}
                    or mechanism.startswith("canopy_")
                    else "exported_mesh_consistency"
                ),
                "investigation": ACTIONS[mechanism],
                "flagged_cases": len(failed),
                "hard_case": hard,
                "representative": typical,
                "passing_control": control,
            }
        )
    return packets, diagnostics


def roof_groups(features, selected, bounds, registered, cases, gaps):
    # Siblings can have different owner tiles. Test the box spanning *all* of
    # their exported extents, including eaves, before reading their measurements.
    parents = defaultdict(list)
    for f in features:
        parent = f.get("parent_id") or re.split(r"[.:]", f["id"], maxsplit=1)[0]
        parents[parent].append(f)
    selected_area = shapely.union_all(
        [shapely.box(*bounds[t]) for t in sorted(selected)]
    )
    for parent, siblings in sorted(parents.items()):
        owners = {row["owner_tile"] for row in siblings}
        if not owners & selected:
            continue
        if not owners <= selected or any(r["clipped_at_selection"] for r in siblings):
            gaps["roof_parents_clipped_or_cross_boundary"] += 1
            continue
        extents = [r.get("mesh_bounds_east_up_south_m") for r in siblings]
        if not all(extents):
            gaps["roof_parents_without_complete_bounds"] += 1
            continue
        box = shapely.box(
            min(b[0][0] for b in extents),
            min(b[0][2] for b in extents),
            max(b[1][0] for b in extents),
            max(b[1][2] for b in extents),
        )
        if not selected_area.covers(box):
            gaps["roof_parents_clipped_or_cross_boundary"] += 1
            continue
        measured = []
        missing = False
        for row in siblings:
            if row["id"] not in registered:
                raise ValueError(
                    "Development feature is missing from the bound work queue"
                )
            if not registered[row["id"]]:
                gaps["facade_features_no_registered_view"] += 1
            roof = row["independent_roof"]
            score = roof.get("screened", {})
            status = score.get("status", roof["status"])
            if not score and status in {"measured", "sparse"}:
                status = "ungraded_no_screened_result"
            hits = score.get("mesh_hits", 0)
            if (
                status != "measured"
                or hits < MIN_HITS
                or score.get("p90_absolute_m") is None
            ):
                missing = True
                gaps[
                    f"roof_feature_{'sparse' if hits or status == 'sparse' else status}"
                ] += 1
                continue
            p90 = float(score["p90_absolute_m"])
            if not math.isfinite(p90):
                raise ValueError("Nonfinite measured roof discrepancy")
            measured.append(
                {
                    "id": parent,
                    "feature": row["id"],
                    "tile": row["owner_tile"],
                    "samples": hits,
                    "value": p90,
                    "failed": p90 > ROOF_LIMIT_M,
                }
            )
        if measured:
            worst = max(measured, key=lambda r: (r["value"], r["feature"]))
            # A measured failure is actionable even when another sibling is sparse.
            # A parent with unmeasured siblings cannot supply a passing control.
            if worst["failed"] or not missing:
                cases["roof_epoch_or_geometry"].append(
                    {
                        **worst,
                        "measured_siblings": len(measured),
                        "total_siblings": len(siblings),
                    }
                )
            else:
                gaps["roof_parents_partial_no_confirmed_failure"] += 1


def environment_groups(tile, data, cases, gaps):
    def ratio(mechanism, n, affected):
        if not 0 <= affected <= n:
            raise ValueError(f"Invalid {mechanism} sample counts in {tile}")
        if n:
            cases[mechanism].append(
                {
                    "id": tile,
                    "tile": tile,
                    "value": affected / n,
                    "samples": n,
                    "flagged_samples": affected,
                    "failed": affected > 0,
                }
            )

    terrain = data["terrain"]
    ratio(
        "terrain_missing",
        terrain["grid_samples"],
        terrain["grid_samples"] - terrain["exported_ground_hits"],
    )
    measured = terrain["independent_ground"]
    n = measured["compared_samples"]
    if n >= MIN_HITS:
        p90 = measured["p90_absolute_m"]
        if p90 is None or not math.isfinite(p90):
            raise ValueError("Invalid independent terrain error")
        cases["terrain_elevation"].append(
            {
                "id": tile,
                "tile": tile,
                "value": p90,
                "samples": n,
                "failed": p90 > GROUND_LIMIT_M,
            }
        )
    else:
        gaps[
            "terrain_tiles_sparse_reference" if n else "terrain_tiles_no_reference"
        ] += 1
    for kind, counts in data["routes"]["by_kind"].items():
        good = counts.get("material_present_at_or_above_terrain", 0)
        buried = counts.get("below_terrain", 0)
        missing = counts.get("route_material_missing", 0)
        ratio(kind + "_buried", good + buried, buried)
        ratio(kind + "_material_missing", good + buried + missing, missing)
        gaps["route_samples_without_terrain"] += counts.get("terrain_unavailable", 0)
    for kind, hits in (
        ("water", "exported_water_hits"),
        ("groundcover", "material_hits"),
    ):
        group = data[kind]
        n = group["mapped_positions"]
        observed = group[hits]
        ratio(kind + "_missing", n, n - observed)
        ratio(kind + "_buried", observed, observed - group["at_or_above_ground"])
    canopy = data["vegetation"]
    eligible, positive = (
        canopy["proxy_assessable_samples"],
        canopy["tall_green_reference_samples"],
    )
    if not eligible:
        gaps["canopy_tiles_no_assessable_reference"] += 1
    ratio("canopy_missing_proxy", positive, canopy["reference_without_exported_crown"])
    ratio(
        "canopy_outside_proxy",
        eligible - positive,
        canopy["exported_crown_outside_reference_proxy"],
    )


def group_review(directory, tiles):
    directory = Path(directory)
    selected = set(tiles)
    if not selected:
        raise ValueError("Specify at least one development tile")

    def read(name):
        return json.loads((directory / name).read_bytes())

    summary, buildings, env = (
        read(n) for n in ("summary.json", "buildings.json", "environment.json")
    )
    digest = summary["assembly_sha256"]
    if (
        digest != buildings["assembly_sha256"]
        or digest != env["assembly_sha256"]
        or not (
            summary["bounds_wsen"] == buildings["bounds_wsen"] == env["bounds_wsen"]
        )
    ):
        raise ValueError("Review geometry or region identity differs")
    if selected - env["tiles"].keys():
        raise ValueError("Unknown development tile")
    bounds = {}
    registered = {}
    with (directory / "work-queue.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["tile"] not in selected:
                continue
            if r["assembly_sha256"] != digest:
                raise ValueError("Work item belongs to another assembly")
            if r["kind"] == "environment":
                if r["tile"] in bounds:
                    raise ValueError("Duplicate development tile in queue")
                bounds[r["tile"]] = r["tile_bounds_east_south_m"]
            elif r["kind"] == "building":
                if r["id"] in registered:
                    raise ValueError("Duplicate development building in queue")
                registered[r["id"]] = r["facade_status"] == "registered_view_measured"
    if set(bounds) != selected:
        raise ValueError("Development tile bounds missing")
    if len({r["id"] for r in buildings["features"]}) != len(buildings["features"]):
        raise ValueError("Duplicate roof feature")
    cases, gaps = defaultdict(list), Counter()
    roof_groups(buildings["features"], selected, bounds, registered, cases, gaps)
    for t in sorted(selected):
        environment_groups(t, env["tiles"][t], cases, gaps)
    packets, diagnostics = build_packets(cases)
    subjects = {
        (
            "building" if p["mechanism"] == "roof_epoch_or_geometry" else "tile",
            row["id"],
        )
        for p in packets
        for row in (p["hard_case"], p["representative"], p["passing_control"])
        if row is not None
    }
    return {
        "schema": 1,
        "assembly_sha256": digest,
        "development_tiles": sorted(selected),
        "source_mode": "global_coarse_fallback"
        if "global_snapshot_sha256" in env["survey_snapshot_ids"]
        else "regional_survey",
        "independent_roof_survey_available": bool(
            buildings["earlier_lidar_snapshot_sha256"]
        ),
        "packet_count": len(packets),
        "distinct_buildings_or_tiles_in_examples": len(subjects),
        "packets": packets,
        "measured_case_counts": diagnostics,
        "evidence_gaps": dict(sorted((k, v) for k, v in gaps.items() if v)),
        "rules": {
            "roof_screened_min_hits": MIN_HITS,
            "roof_p90_discrepancy_m": ROOF_LIMIT_M,
            "ground_min_hits": MIN_HITS,
            "ground_p90_discrepancy_m": GROUND_LIMIT_M,
            "surface_value": "flagged fraction at observed locations",
            "case_units": "one OSM parent for roofs, one development tile for each environment test",
        },
        "interpretation": "Cases propose a shared rule and measure specific discrepancies. Neither packet count nor passing controls establish repair, total accuracy, or agent calls saved. A single failure fills both example roles. A null control means no comparable passing development case.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument(
        "--tile",
        action="append",
        required=True,
        help="Development tile allowed in agent packets. Repeat for each selected tile.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = group_review(args.review, args.tile)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_json(args.output, result)
    print(
        f"{result['packet_count']} shared-rule proposal packets from {len(result['development_tiles'])} development tiles"
    )


if __name__ == "__main__":
    main()
