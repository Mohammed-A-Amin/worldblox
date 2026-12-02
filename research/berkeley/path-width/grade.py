"""Grade local widths and horizontal side positions, with unscored boundaries retained."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = (
    "default",
    "contrast",
    "vegetation",
    "relative",
    "agreement",
    "agreement_centered",
    "relative_centered",
    "relative_laser",
    "agreement_laser",
)


def stats(vals):
    if not vals:
        return {"n": 0}
    a = np.asarray(vals)
    return {
        "n": len(a),
        "median_m": round(float(np.median(a)), 3),
        "mean_m": round(float(a.mean()), 3),
        "p90_m": round(float(np.quantile(a, 0.9)), 3),
    }


def compare(r, mode):
    e = np.array([-1, 1]) * r["base"] / 2
    arm = mode.removesuffix("_centered")
    predicted = r["predictions"].get(arm, {}).get("edges")
    accepted = predicted is not None
    if accepted:
        e = np.array(predicted)
        if mode.endswith("_centered"):
            e = e - e.mean()
    gt = [r["left"], r["right"]]
    known = [i for i, v in enumerate(gt) if v is not None]
    side = [float(abs(e[i] - gt[i])) for i in known]
    base = np.array([-1, 1]) * r["base"] / 2
    if len(known) == 2:
        width = gt[1] - gt[0]
        return (
            accepted,
            side,
            float(abs(e[1] - e[0] - width)),
            float(abs(base[1] - base[0] - width)),
            float(abs(e.mean() - np.mean(gt))),
        )
    return accepted, side, None, None, None


def evaluate(rows, mode, changed_only=False):
    width = []
    side = []
    center = []
    width_diff = []
    agreed = 0
    n_accepted = 0
    for r in rows:
        accepted, e, w, base, c = compare(r, mode)
        n_accepted += int(accepted)
        if changed_only and not accepted:
            continue
        side.extend(e)
        if w is not None:
            width.append(w)
            center.append(c)
            width_diff.append(w - base)
            agreed += int(w <= 0.60 + 1e-9)
    diff = np.asarray(width_diff)
    return {
        "stations": len(rows),
        "source_gate_accepted": n_accepted,
        "observed_width_error": stats(width),
        "observed_signed_normal_edge_error": stats(side),
        "observed_center_displacement_error": stats(center),
        "width_error_within_060m": agreed,
        "paired_width_better_tie_worse_at_025m": [
            int((diff < -0.25).sum()),
            int((np.abs(diff) <= 0.25).sum()),
            int((diff > 0.25).sum()),
        ],
    }


def main():
    refs = json.loads((HERE / "references.json").read_bytes())
    manifest = json.loads((HERE / "reference-manifest.json").read_bytes())["stations"]
    rows = []
    extra = json.loads((HERE / "marina-references.json").read_bytes())["rows"]
    refs["rows"].extend(extra)
    manifest.extend(
        json.loads((HERE / "marina-reference-manifest.json").read_bytes())["stations"]
    )
    for region in ("campus", "ohlone", "marina"):
        d = json.loads((HERE / (region + "-predictions.json")).read_bytes())
        ways = {t["id"]: t for t in d["stations"]}
        laser = json.loads((HERE / (region + "-laser.json")).read_bytes())["cases"]
        for ref, r in zip(refs["rows"], manifest, strict=True):
            if r["region"] != region:
                continue
            assert ref["id"] == r["id"] and ref["region"] == region
            t = ways[r["id"]]
            rows.append(
                {
                    **ref,
                    "stratum": d["sample"][r["id"]],
                    "base": t["baseline_m"],
                    "predictions": {
                        **{
                            k: t[k]
                            for k in ("contrast", "vegetation", "relative", "agreement")
                        },
                        **{k + "_laser": v for k, v in laser[r["id"]].items()},
                    },
                    "center_ndvi": t["center_ndvi"],
                    "center_brightness": t["center_brightness"],
                    "subtype": t["osm_subtype"],
                }
            )
    result = {}
    for region in ("campus", "ohlone", "marina"):
        reg = [r for r in rows if r["region"] == region]
        for st in sorted({r["stratum"] for r in reg}):
            rs = [r for r in reg if r["stratum"] == st]
            result[region + "-" + st] = {
                "evaluated": len(rs),
                "visibility": dict(Counter(r["context"] for r in rs)),
                "modes_w_fallback": {m: evaluate(rs, m) for m in MODES},
                "changed_only": {m: evaluate(rs, m, True) for m in MODES[1:]},
            }
    out = {
        "grade": "Width evaluated on two visible annotated boundaries; horizontal side differences also include single-edge cases. Mean per known side weights two-edge routes twice. Coverage conditioned on evaluation visibility. A class default remains whenever the source gate abstains.",
        "groups": result,
        "cases": rows,
    }
    (HERE / "evaluation.json").write_text(
        json.dumps(out, indent=1, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
