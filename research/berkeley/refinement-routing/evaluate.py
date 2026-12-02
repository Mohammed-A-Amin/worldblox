"""Retrospective, geographically separated diagnostic of compile-time roof review signals."""

import argparse
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from math import ceil
from pathlib import Path

REGION = Path("build/berkeley-groundcover-canopy")
GRADES = Path("build/berkeley-release-review/buildings.json")
BUDGET = 0.25
ERROR_M = 2.0
RECALL = 0.90


def load_rows(region, path):
    manifest = json.loads((region / "manifest.json").read_bytes())
    replacement = json.loads((region / "with-south-hall.json").read_bytes())
    report = json.loads(path.read_bytes())
    if (
        report["assembly_sha256"] != replacement["output_sha256"]
        or manifest["assembly_sha256"] != replacement["campus_source_sha256"]
    ):
        raise ValueError("Construction and surface-grade assembly receipts differ")
    compiled = {row["id"]: row for row in manifest["features"]}
    grades = {row["id"]: row for row in report["features"]}
    if (
        compiled.keys() != grades.keys()
        or len(compiled) != len(manifest["features"])
        or len(grades) != len(report["features"])
    ):
        raise ValueError("Ambiguous or incomplete one-to-one feature join")

    # Group OSM multipart siblings and buffer using full exported bounds so a footprint
    # cannot straddle the development and test areas. Position is only used to split.
    extents = defaultdict(list)
    rows = []
    for fid, item in sorted(compiled.items()):
        grade = grades[fid]
        parent = re.split(r"[.:]", fid)[0]
        bounds = grade["mesh_bounds_east_up_south_m"]
        extents[parent].extend([bounds[0][0], bounds[1][0]])
        pieces = item["pieces"]
        source_area = grade["footprint"]["source_area_m2"]
        relief = max(p["max_roof_elevation_m"] for p in pieces) - min(
            p["min_roof_elevation_m"] for p in pieces
        )
        density = sum(p["roof_samples"] for p in pieces) / source_area
        screened = grade["independent_roof"].get("screened", {})
        error = (
            screened.get("p90_absolute_m")
            if screened.get("status") == "measured"
            else None
        )
        rows.append(
            {
                "id": fid,
                "parent": parent,
                "relief_m": relief,
                "samples_per_m2": density,
                "screened_p90_m": error,
                "failure": error > ERROR_M if error is not None else None,
            }
        )
    for row in rows:
        xs = extents[row["parent"]]
        if row["id"] == replacement["feature_id"]:
            row["split"] = "specialist_overlay"
        elif max(xs) <= 0.45 * manifest["width_m"]:
            row["split"] = "development"
        elif min(xs) >= 0.55 * manifest["width_m"]:
            row["split"] = "evaluation"
        else:
            row["split"] = "buffer"
    return rows, report["assembly_sha256"]


def summarize(rows, chosen):
    graded = [r for r in rows if r["failure"] is not None]
    selected = [r for r in rows if r["id"] in chosen]
    failures = sum(r["failure"] for r in graded)
    tp = sum(r["failure"] is True for r in selected)
    fp = sum(r["failure"] is False for r in selected)
    return {
        "features": len(rows),
        "measured": len(graded),
        "unknown": len(rows) - len(graded),
        "measured_failures": failures,
        "routed_total": len(selected),
        "routed_known_failures": tp,
        "routed_known_nonfailures": fp,
        "routed_unknown": len(selected) - tp - fp,
        "missed_known_failures": failures - tp,
        "unrouted_unknown": sum(
            r["failure"] is None and r["id"] not in chosen for r in rows
        ),
        "recall_on_known_failures": tp / failures if failures else None,
        "precision_among_measured_routed": tp / (tp + fp) if tp + fp else None,
        "expected_known_failures_at_uniform_random_same_budget": failures
        * len(selected)
        / len(rows),
    }


def budget_ids(rows, key):
    order = sorted(rows, key=lambda r: (-r[key], r["id"]))
    return {r["id"] for r in order[: ceil(BUDGET * len(order))]}


def evaluate(region, path):
    rows, digest = load_rows(region, path)
    dev = [row for row in rows if row["split"] == "development"]
    evaluation = [row for row in rows if row["split"] == "evaluation"]
    # Convert unlike units to empirical percentiles using only the development features.
    # A larger roof relief and a lower primary point density are the two risk hypotheses.
    relief = sorted(r["relief_m"] for r in dev)
    sparsity = sorted(-r["samples_per_m2"] for r in dev)
    for row in rows:
        row["relief"] = bisect_right(relief, row["relief_m"]) / len(dev)
        row["sparsity"] = bisect_right(sparsity, -row["samples_per_m2"]) / len(dev)
        row["mean"] = (row["relief"] + row["sparsity"]) / 2
    options = ("relief", "sparsity", "mean")
    development = {k: summarize(dev, budget_ids(dev, k)) for k in options}
    key = max(options, key=lambda k: development[k]["routed_known_failures"])
    failure_scores = sorted((r[key] for r in dev if r["failure"] is True), reverse=True)
    if not failure_scores:
        raise ValueError("No development failures to calibrate a recall cutoff")
    cutoff = failure_scores[ceil(RECALL * len(failure_scores)) - 1]
    budget = budget_ids(evaluation, key)
    high = {r["id"] for r in evaluation if r[key] >= cutoff}
    for r in rows:
        r["budget_routed"] = r["id"] in budget if r["split"] == "evaluation" else None
        r["recall_threshold_routed"] = (
            r["id"] in high if r["split"] == "evaluation" else None
        )
    return {
        "assembly_sha256": digest,
        "input_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in (region / "manifest.json", region / "with-south-hall.json", path)
        },
        "failure_definition": "Earlier-flight screened roof p90 > 2 m and at least 20 screened mesh hits. Unknown covers sparse or unavailable labels.",
        "budget_fraction": BUDGET,
        "development_recall_target": RECALL,
        "split": "Entire OSM parent bounds at or west of 45% vs at or east of 55% of east/west span; middle and boundary-crossing features buffered. Replaced South Hall excluded.",
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "development_budget_results": development,
        "development_winner": key,
        "development_cutoff": cutoff,
        "development_at_recall_cutoff": summarize(
            dev, {r["id"] for r in dev if r[key] >= cutoff}
        ),
        "evaluation_at_budget": summarize(evaluation, budget),
        "evaluation_at_development_recall_cutoff": summarize(evaluation, high),
        "features": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", type=Path, default=REGION)
    parser.add_argument("--grades", type=Path, default=GRADES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.region, args.grades)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"features", "input_sha256"}},
            indent=2,
        )
    )
