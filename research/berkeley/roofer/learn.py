"""Learn one shared choice between roof sources from a bounded number of graded examples."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from worldblox.export import write_json

HERE = Path(__file__).resolve().parent


def predictors(r, data):
    if (
        data.get("mode") != "standard"
        or r.get("original_primary_p90_m") is None
        or data.get("primary_rmse_m") is None
        or data.get("primary_nodata_fraction") is None
        or r["triangles"]["worldblox"] <= r["triangles"]["native_with_fallback"]
    ):
        return None
    return [
        np.log1p(r["original_primary_p90_m"]),
        np.log1p(r["native_primary_p90_m"]),
        np.log1p(data["primary_rmse_m"]),
        data["primary_nodata_fraction"],
        np.log(r["triangles"]["worldblox"] / r["triangles"]["native_with_fallback"]),
        np.log1p(r["common_primary"]),
    ]


def diverse(x):
    nearest = ((x - np.median(x, axis=0)) ** 2).sum(axis=1)
    choice = int(np.argmin(nearest))
    order = []
    d = np.full(len(x), np.inf)
    for _ in range(len(x)):
        order.append(choice)
        d = np.minimum(d, ((x - x[choice]) ** 2).sum(axis=1))
        d[order] = -np.inf
        choice = int(np.argmax(d))
    return order


def predict(params, x):
    z = np.clip((np.asarray(x) - params["mean"]) / params["scale"], -3, 3)
    return float(z @ params["coefficients"] + params["intercept"])


def learn(x, y, selected, mu, sigma):
    z, target = np.clip((x[selected] - mu) / sigma, -3, 3), np.clip(y[selected], -1, 1)
    center = z.mean(axis=0)
    a = z - center
    w = np.linalg.solve(a.T @ a + np.eye(z.shape[1]), a.T @ (target - target.mean()))
    return {
        "coefficients": w.tolist(),
        "intercept": float(target.mean() - center @ w),
        "mean": mu.tolist(),
        "scale": sigma.tolist(),
    }


def score(rows, picked):
    values, changes = [], []
    hits = triangles = 0
    for r in rows:
        active = r["id"] in picked
        key = "native_with_fallback" if active else "worldblox"
        triangles += r["triangles"][key]
        hits += r.get("native_with_fallback_hits" if active else "original_hits", 0)
        if "errors_m" in r:
            old = r["errors_m"]["worldblox"]["p90"]
            value = r["errors_m"][key]["p90"]
            values.append(value)
            changes.append(value - old)
    return {
        "features": len(rows),
        "select_native": len(picked),
        "measured": len(values),
        "mean_per_building_p90_m": float(np.mean(values)) if values else None,
        "over_2m": sum(v > 2 for v in values),
        "better_over_5cm": sum(v < -0.05 for v in changes),
        "worse_over_5cm": sum(v > 0.05 for v in changes),
        "hits": hits,
        "triangles": triangles,
    }


def experiment(grades, run, zones):
    rows = grades["records"]
    by_id = {r["id"]: r for r in rows}
    x_by_id = {
        r["id"]: feature
        for r in rows
        if (feature := predictors(r, run["features"][r["id"]])) is not None
    }
    dev = {}
    for k in sorted(x_by_id):
        if zones[k]["split"] == "development" and "errors_m" in by_id[k]:
            dev.setdefault(zones[k]["parent"], k)
    ids = sorted(dev.values())
    x = np.asarray([x_by_id[k] for k in ids])
    y = np.array(
        [
            by_id[k]["errors_m"]["worldblox"]["p90"]
            - by_id[k]["errors_m"]["native_with_fallback"]["p90"]
            for k in ids
        ]
    )
    mu = x.mean(axis=0)
    sigma = np.maximum(x.std(axis=0), 1e-6)
    orders = {"diverse": diverse(np.clip((x - mu) / sigma, -3, 3))}
    for s in range(4):
        orders[f"hash-{s}"] = sorted(
            range(len(ids)),
            key=lambda i: hashlib.sha256(f"{s}/{ids[i]}".encode()).digest(),
        )
    east = [r for r in rows if zones[r["id"]]["split"] == "evaluation"]
    results = {}
    frozen = {}
    for key, order in orders.items():
        result = {}
        for n in sorted({min(n, len(ids)) for n in (4, 8, 16, 32, len(ids))}):
            take = order[:n]
            model = learn(x, y, take, mu, sigma)
            picks = {
                r["id"]
                for r in east
                if r["id"] in x_by_id and predict(model, x_by_id[r["id"]]) > 0.05
            }
            result[str(n)] = {
                "labels": [ids[i] for i in take],
                "metrics": score(east, picks),
                "selected": sorted(picks),
                "model": model,
            }
            if key == "diverse" and n == 8:
                frozen = model
        results[key] = result
    return {
        "training_parents": len(ids),
        "experiments": results,
        "frozen_eight": frozen,
        "baselines": {
            "original": score(east, set()),
            "native": score(
                east, {r["id"] for r in east if r["native_status"] == "exported"}
            ),
            "construction_gate": score(
                east, {r["id"] for r in east if r["route"] == "use_native"}
            ),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--grades", type=Path, default=HERE / "campus-decimated.json")
    p.add_argument(
        "--run", type=Path, default=Path("build/roofer-campus-decimated/run.json")
    )
    a = p.parse_args()
    read = lambda f: json.loads(f.read_bytes())
    zones = read(HERE.parent / "refinement-routing/results.json")["features"]
    result = experiment(read(a.grades), read(a.run), {r["id"]: r for r in zones})
    write_json(a.output, result)
    print(
        [
            (n, r["metrics"]["mean_per_building_p90_m"])
            for n, r in result["experiments"]["diverse"].items()
        ]
    )
