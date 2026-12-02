"""Measure an exterior roof-edge break independently of any vertical facade support."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from points import HERE, digest

from worldblox.export import write_json

LIMIT = 3.0
RES = 0.25
BINS = np.arange(-LIMIT, LIMIT + RES * 0.5, RES)
MID = (BINS[:-1] + BINS[1:]) / 2
CUTS = BINS[2:-2]


def station(points):
    if len(points) < 12:
        return {"status": "few_raw_returns"}
    _, x, y, cls, first, order = points.T
    inner = (x <= -1.5) & (first == 1)
    floor = (x >= 1.5) & (cls == 2)
    if inner.sum() < 2 or floor.sum() < 2:
        return {"status": "missing_interior_or_observed_ground"}
    low = float(np.quantile(y[floor], 0.25))
    top = float(np.median(y[inner]))
    h = top - low
    if h < 3:
        return {"status": "low_or_ambiguous_interior"}
    hi = (first == 1) & (abs(y - top) <= 1.75)
    lo = (first == 1) & (abs(y - low) <= 1.25) & ~hi
    a = np.histogram(x[hi], bins=BINS)[0]
    b = np.histogram(x[lo], bins=BINS)[0]
    valid = a + b > 0
    inner_bins = valid & (MID <= -1.5)
    outer_bins = valid & (MID >= 1.5)
    if valid.sum() < 8 or inner_bins.sum() < 2 or outer_bins.sum() < 2:
        return {"status": "sparse_horizontal_bins"}
    p = np.divide(a, a + b, out=np.zeros_like(a, dtype=float), where=valid)
    if p[inner_bins].mean() < 0.70 or p[outer_bins].mean() > 0.30:
        return {"status": "ambiguous_end_bands"}
    loss = np.mean(
        np.where(MID[None, valid] <= CUTS[:, None], 1 - p[None, valid], p[None, valid]),
        axis=1,
    )
    if loss.min() > 0.15:
        return {"status": "no_coherent_break"}
    # Equal loss is possible between populated bins. Bracket the midpoint and
    # keep the quantization resolution explicit instead of favoring one side.
    best = CUTS[np.isclose(loss, loss.min(), rtol=0, atol=1e-12)]
    offset = float(RES * np.round(np.median(best) / RES))
    result = {
        "status": "roof_supported",
        "roof_edge_m": offset,
        "roof_height_band_m": h,
        "break_loss": float(loss.min()),
        "break_tie_span_m": float(best[-1] - best[0]),
    }
    mid = (
        (first == 1)
        & ((order == 1) | (cls == 6))
        & (y > low + 0.20 * h)
        & (y < low + 0.80 * h)
    )
    if mid.sum() < 4:
        return result
    counts = np.histogram(x[mid], bins=BINS)[0]
    peak = int(np.argmax(counts))
    chosen = mid & (x >= BINS[peak]) & (x < BINS[peak + 1])
    if (
        counts[peak] / mid.sum() < 0.45
        or chosen.sum() < 4
        or len(np.unique(np.floor(y[chosen] - low))) < 2
    ):
        return result
    result["wall_plane_m"] = float(np.median(x[chosen]))
    return result


def aggregate(values):
    if len(values) < 3:
        return None
    med = float(np.median(values))
    mad = float(np.median(abs(np.asarray(values) - med)))
    return med if mad <= 0.35 else None


def measure(points, length, shift=0.0):
    starts = np.arange(2 + shift, length - 2 - 3 + 1e-8, 3.0)
    along = points[:, 0]
    order = np.argsort(along)
    points = points[order]
    along = along[order]
    trials = [
        station(points[along.searchsorted(s) : along.searchsorted(s + 3)])
        for s in starts
    ]
    roofs = [r["roof_edge_m"] for r in trials if "roof_edge_m" in r]
    walls = [r["wall_plane_m"] for r in trials if "wall_plane_m" in r]
    return {
        "stations": len(trials),
        "station_outcomes": dict(Counter(r["status"] for r in trials)),
        "roof_stations": len(roofs),
        "median_roof_edge_m": aggregate(roofs),
        "wall_stations": len(walls),
        "median_wall_plane_m": aggregate(walls),
        "ties_over_half_m": sum(r.get("break_tie_span_m", 0) > 0.50 for r in trials),
    }


def compare(group, independent):
    ready = [r for r in group if r[independent]["median_roof_edge_m"] is not None]
    paired = [r for r in ready if r["primary"]["median_roof_edge_m"] is not None]
    metrics = {}
    for name in ("zero", "apron_045m", "source_with_zero_fallback"):
        truth = np.array([r[independent]["median_roof_edge_m"] for r in ready])
        y = np.array([r["predictions_m"][name] for r in ready])
        if not len(y):
            metrics[name] = {"scored": 0}
            continue
        e = y - truth
        d = abs(e) - abs(truth)
        # Include a parent-balanced error, since up to two edges can belong to one exterior.
        parents = sorted({r["parent"] for r in ready})
        by = [
            np.mean([abs(a) for r, a in zip(ready, e) if r["parent"] == p])
            for p in parents
        ]
        by_delta = np.array(
            [
                np.mean([v for r, v in zip(ready, d) if r["parent"] == p])
                for p in parents
            ]
        )
        rng = np.random.default_rng(180)
        bootstrap = np.mean(
            rng.choice(by_delta, size=(2000, len(parents)), replace=True), axis=1
        )
        metrics[name] = {
            "parent_resampled_difference_vs_zero_ci95_m": np.quantile(
                bootstrap, [0.025, 0.975]
            ).tolist(),
            "scored": len(e),
            "mean_absolute_m": float(np.mean(abs(e))),
            "equal_parent_mean_absolute_m": float(np.mean(by)),
            "median_absolute_m": float(np.median(abs(e))),
            "p90_absolute_m": float(np.quantile(abs(e), 0.90)),
            "mean_signed_m": float(e.mean()),
            "improved_over_025": int((d < -0.25).sum()),
            "harmed_over_025": int((d > 0.25).sum()),
        }
    return {
        "all_edges": len(group),
        "all_parents": len({r["parent"] for r in group}),
        "construction_roof_supported": sum(
            r["primary"]["median_roof_edge_m"] is not None for r in group
        ),
        "independent_roof_supported": len(ready),
        "joint_roof_supported": len(paired),
        "independent_scored_parents": len({r["parent"] for r in ready}),
        "both_wall_proxies": sum(
            r["primary"]["median_wall_plane_m"] is not None
            and r[independent]["median_wall_plane_m"] is not None
            for r in group
        ),
        "independently_corroborated_eave_parents": len(
            {r["parent"] for r in group if r["corroborated_eave"]}
        ),
        "metrics": metrics,
    }


def run(folder):
    source = json.loads((folder / "edges.json").read_bytes())
    rows = []
    src = source["flights"]
    ids = sorted(source["features"])

    def flight(label):
        path = folder / (label + ".npz")
        if digest(path) != src[label]["cropped_sha256"]:
            raise ValueError("Changed return extraction")
        return np.load(path)

    with flight("primary_lidar") as primary:
        for k in ids:
            edge = source["features"][k]
            p = measure(primary[k], edge["length_m"])
            estimated = p["median_roof_edge_m"]
            rows.append(
                {
                    "id": k,
                    "parent": edge["parent"],
                    "zone": edge["zone"],
                    "edge_index": edge["edge_index"],
                    "length_m": edge["length_m"],
                    "primary": p,
                    "predictions_m": {
                        "zero": 0.0,
                        "apron_045m": 0.45,
                        "source_with_zero_fallback": estimated
                        if estimated is not None
                        else 0.0,
                    },
                }
            )
    write_json(folder / "frozen-predictions.json", rows)
    with flight("evaluation_only_lidar") as ref:
        for r in rows:
            raw = ref[r["id"]]
            r["reference"] = measure(raw, r["length_m"], shift=1.5)
            r["aligned_reference"] = measure(raw, r["length_m"])
            r["corroborated_eave"] = False
            roof1, wall1 = (
                r["primary"]["median_roof_edge_m"],
                r["primary"]["median_wall_plane_m"],
            )
            roof2, wall2 = (
                r["reference"]["median_roof_edge_m"],
                r["reference"]["median_wall_plane_m"],
            )
            if None not in (roof1, wall1, roof2, wall2):
                g1, g2 = roof1 - wall1, roof2 - wall2
                r["primary_roof_minus_wall_m"] = g1
                r["independent_roof_minus_wall_m"] = g2
                r["corroborated_eave"] = (
                    g1 >= 0.35
                    and g2 >= 0.35
                    and abs(g1 - g2) <= 0.25
                    and abs(roof1 - roof2) <= 0.35
                    and abs(wall1 - wall2) <= 0.35
                )
    groups = {
        "all": rows,
        **{
            z: [r for r in rows if r["zone"] == z]
            for z in sorted({r["zone"] for r in rows})
        },
    }
    return {
        "region": source["region"],
        "protocol_sha256": digest(HERE / "protocol.md"),
        "selection": source["selection"],
        "map": source["map"],
        "raw_flights": source["flights"],
        "predict_before_evaluation_sha256": digest(folder / "frozen-predictions.json"),
        "sensitivity": "Independent shifted stations are primary. Same-origin windows are an observation sensitivity test.",
        "groups": {k: compare(g, "reference") for k, g in groups.items()},
        "aligned_station_sensitivity": compare(rows, "aligned_reference"),
        "records": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    out = run(a.folder)
    write_json(a.report, out)
    print(json.dumps(out["groups"]["all"], indent=2))
