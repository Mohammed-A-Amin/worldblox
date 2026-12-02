"""Evaluate the fixed native diagnostics rule from the campus protocol."""

import argparse
import json
from pathlib import Path

from research.berkeley.roofer.campus_grade import summarize
from worldblox.export import write_json


def accept(row, native):
    return (
        row.get("original_primary_p90_m") is not None
        and native.get("mode") == "standard"
        and native.get("primary_rmse_m") is not None
        and native["primary_rmse_m"] <= 0.50
        and native.get("primary_nodata_fraction") is not None
        and native["primary_nodata_fraction"] <= 0.20
        and row["native_primary_p90_m"] <= row["original_primary_p90_m"] + 0.25
        and row["triangles"]["native_with_fallback"] < row["triangles"]["worldblox"]
    )


def score(grades, run):
    if (
        grades["construction_snapshot"] != run["construction_snapshot"]
        or grades["input"] != run["mode"]
    ):
        raise ValueError("Grading and reconstruction receipts differ")
    rows = []
    for r in grades["records"]:
        native = run["features"][r["id"]]
        use = accept(r, native)
        key = "native_with_fallback" if use else "worldblox"
        selected = {
            **r,
            "route": "use_native" if use else "retain",
            "triangles": {**r["triangles"], "selector": r["triangles"][key]},
        }
        if "errors_m" in r:
            selected["errors_m"] = {**r["errors_m"], "selector": r["errors_m"][key]}
        if "original_hits" in r:
            selected["selector_hits"] = (
                r["native_with_fallback_hits"] if use else r["original_hits"]
            )
        rows.append(selected)
    return {
        "input": run["mode"],
        "campus": summarize(rows),
        "east": summarize([r for r in rows if r["zone"] == "east"]),
        "feature_decisions": {r["id"]: r["route"] for r in rows},
        "construction_snapshot": grades["construction_snapshot"],
        "evaluation_snapshot": grades["evaluation_snapshot"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grades", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = score(json.loads(a.grades.read_bytes()), json.loads(a.run.read_bytes()))
    write_json(a.output, result)
    print(result["campus"]["selector"])
