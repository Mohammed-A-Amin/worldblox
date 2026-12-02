"""Summarize one blinded width-selection experiment with its visibility denominators."""

import json
from collections import Counter

import numpy as np
from grade import HERE, compare
from paths import REGIONS


def read(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def paired_interval(cases, mode):
    # Way-level conditional resampling, descriptive only in these spatially small samples.
    diffs = []
    for r in cases:
        _, _, w, default, _ = compare(r, mode)
        if w is not None:
            diffs.append(w - default)
    if not diffs:
        return None
    rng = np.random.default_rng(1721)
    sample = rng.choice(diffs, size=(3000, len(diffs)), replace=True).mean(axis=1)
    return {
        "n": len(diffs),
        "paired_mean_difference_m": round(float(np.mean(diffs)), 3),
        "descriptive_way_bootstrap_p025_p975_m": np.quantile(sample, [0.025, 0.975])
        .round(3)
        .tolist(),
    }


def main():
    ref = read("evaluation")
    summaries = {}
    for reg in REGIONS:
        p = read(reg + "-predictions")
        l = read(reg + "-laser")["cases"]
        random = [
            r for r in ref["cases"] if r["region"] == reg and r["stratum"] == "random"
        ]
        n = []
        for r in random:
            n.append(int(r["left"] is not None) + int(r["right"] is not None))
        arms = (
            "contrast",
            "vegetation",
            "relative",
            "agreement",
            "relative_centered",
            "agreement_centered",
            "relative_laser",
            "agreement_laser",
        )
        summaries[reg] = {
            "eligible_way_midpoints": len(p["stations"]),
            "all_station_acceptance": {
                "contrast": sum(bool(t["contrast"]["edges"]) for t in p["stations"]),
                "vegetation": sum(
                    bool(t["vegetation"]["edges"]) for t in p["stations"]
                ),
                "relative": sum(bool(t["relative"]["edges"]) for t in p["stations"]),
                "agreement": sum(bool(t["agreement"]["edges"]) for t in p["stations"]),
                **{
                    arm + "_laser": sum(bool(t[arm]["edges"]) for t in l.values())
                    for arm in ("relative", "agreement")
                },
            },
            "random_reference_visibility": {
                k: n.count(count)
                for k, count in (("both_edges", 2), ("one_edge", 1), ("zero_edges", 0))
            },
            "random_width_error_change_vs_default_by_way": {
                m: paired_interval(random, m) for m in arms
            },
            "random_incomplete_reference_reasons": dict(
                Counter(
                    r["context"]
                    for r in random
                    if r["left"] is None or r["right"] is None
                )
            ),
        }
    repeat = read("repeat-evaluation")
    out = {
        "decision": "Retain class widths for normal generation. Keep independently corroborated relative-NIR estimates as candidate widths in calibrated, grassy neighborhoods and preserve the mapped center. The waterfront and Ohlone did not substantiate a general optical width correction. Missing boundaries must remain unknown to graders; additional agent reviews cannot measure invisible ground.",
        "regions": summaries,
        "evidence": {
            "2020_labels": len(ref["cases"]),
            "2017_repeat_sites": repeat["cases_drawn"],
            "repeat_width_agreement_m": repeat["common_width_differences"],
            "repeat_side_agreement_m": repeat["common_side_differences"],
        },
        "scope": "571 eligible ordinary pedestrian way midpoints in three local grids. One station per way. Scores compare offline local cross-sections; the production mesh is unchanged. The 2020 city aerial and 2022 NAIP are distinct acquisitions. Two seasons and provider horizontal reference can shift pavement edges. A repeat study uses City 2017 imagery. Way-level bootstrap represents only conditional sample spread, ignores spatial and capture correlation; partial, occluded and off-image pairs remain missing. The same interpreter marked all three grids. The two park selections share one city/imagery provider.",
        "replay": [
            "From repo root, create build/path-width. For each campus, ohlone, marina run paths.py REGION followed by laser.py REGION with PYTHONPATH=. and this repo geo dependencies.",
            "reference.py (campus and Ohlone), reference.py --region marina to fetch the 2020 native 3-inch chips used by the blinded annotations; tif SHA-256 is retained per station.",
            "grade.py; repeat_reference.py for 2017 city chips; repeat_grade.py; decision.py. Numerical annotations live in references.json, marina-references.json and repeat-references.json.",
        ],
    }
    (HERE / "selection.json").write_text(
        json.dumps(out, sort_keys=True, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
