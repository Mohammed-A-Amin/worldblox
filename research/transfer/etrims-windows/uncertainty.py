"""Paired image bootstrap and matched-cost random policies for the frozen crop router."""

import json
from pathlib import Path

import numpy as np

from worldblox.export import write_json

HERE = Path(__file__).resolve().parent


def pr(counts):
    return np.stack(
        (
            counts[..., 0] / np.maximum(1, counts[..., 0] + counts[..., 1]),
            counts[..., 0] / np.maximum(1, counts[..., 0] + counts[..., 2]),
        ),
        axis=-1,
    )


def evaluate(path):
    data = json.loads(path.read_bytes())
    cases = data["images"]
    n = len(cases)
    totals = np.asarray(
        [
            [[s[k] for k in ("tp", "fp", "fn")] for s in c["per_selection_scores"]]
            for c in cases
        ]
    )
    rng = np.random.default_rng(14631)
    sample = rng.integers(0, n, (10000, n))
    i = np.arange(n)
    learned = totals[i, [2 + c["drop_by_rule"]["learned"] for c in cases]]
    intervals = {}
    for method in ("all", "anchors", "hash"):
        control = (
            totals[:, 1]
            if method == "all"
            else totals[i, [2 + c["drop_by_rule"][method] for c in cases]]
        )
        diffs = pr(learned[sample].sum(axis=1)) - pr(control[sample].sum(axis=1))
        intervals[method] = {
            key: np.quantile(diffs[:, j], [0.025, 0.5, 0.975]).tolist()
            for j, key in enumerate(("precision", "recall"))
        }
    chosen = rng.integers(2, 6, (10000, n))
    averages = pr(totals[i, chosen].sum(axis=1))
    val = pr(learned.sum(axis=0))
    return {
        "images": n,
        "resample_unit": "individual source image, spatial correlation across photos is not measured",
        "resamples": 10000,
        "seed": 14631,
        "paired_differences_q025_q50_q975": intervals,
        "matched_cost_random_precision_recall_q025_q50_q975": np.quantile(
            averages, [0.025, 0.5, 0.975], axis=0
        ).tolist(),
        "fraction_random_with_equal_or_higher_recall": float(
            np.mean(averages[:, 1] >= val[1])
        ),
        "fraction_random_with_equal_or_higher_precision_and_recall": float(
            np.mean((averages >= val).all(axis=1))
        ),
    }


if __name__ == "__main__":
    write_json(
        HERE / "priority-intervals.json",
        {k: evaluate(HERE / f"priority-{k}.json") for k in ("development", "transfer")},
    )
