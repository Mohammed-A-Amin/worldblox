"""Verify the sealed request/already-applied correction before opening the comprehensive annotations."""

import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from select_seed import HERE, digest, iou


def report(pred, truth, threshold, mpp):
    scores = np.array(
        [
            [
                iou(a["box"], b["box"])
                if a["panel"] == b["panel"] and a["class"] == b["class"]
                else 0.0
                for b in truth
            ]
            for a in pred
        ]
    ).reshape((len(pred), len(truth)))
    pairs = linear_sum_assignment(
        -((scores >= threshold).astype(float) * 1000 + scores)
    )
    obs = []
    for i, j in zip(*pairs):
        if scores[i, j] < threshold:
            continue
        a = pred[i]["box"]
        b = truth[j]["box"]
        obs.append(
            {
                "prediction": int(i),
                "truth": truth[j]["id"],
                "iou": scores[i, j],
                "predicted_width_m": (a[2] - a[0]) * mpp,
                "oracle_width_m": (b[2] - b[0]) * mpp,
                "signed_width_delta_m": ((a[2] - a[0]) - (b[2] - b[0])) * mpp,
            }
        )
    w = [abs(o["signed_width_delta_m"]) for o in obs]
    return {
        "threshold": threshold,
        "count": len(pred),
        "truth_count": len(truth),
        "matched": len(obs),
        "false_positive": len(pred) - len(obs),
        "missed": len(truth) - len(obs),
        "precision": len(obs) / len(pred) if pred else None,
        "recall": len(obs) / len(truth) if truth else None,
        "matched_width_mae_m": float(np.mean(w)) if w else None,
        "matched_width_max_absolute_m": max(w) if w else None,
        "matches": obs,
        "missed_ids": sorted({t["id"] for t in truth} - {x["truth"] for x in obs}),
    }


def main():
    r = json.loads((HERE / "frozen-request.json").read_bytes())
    a = json.loads((HERE / "frozen-one.json").read_bytes())
    oracle = json.loads((HERE / "oracle.json").read_bytes())
    assert (
        a["request_sha256"]
        == digest(HERE / "frozen-request.json")
        == oracle["before_oracle_request_sha256"]
    )
    assert a["label_sha256"] == digest(HERE / "one-label.json")
    assert digest(HERE / "frozen-one.json") == oracle["before_oracle_one_sha256"]
    assert digest(HERE / "select_seed.py") == r["algorithm_sha256"]
    seed = a["seed"]
    m = oracle["scale_bar"]["metres_per_px"]
    tx = oracle["visible_assemblies"]
    near = max(
        (b for b in tx if b["class"] == seed["class"] and b["panel"] == seed["panel"]),
        key=lambda b: iou(b["box"], seed["box"]),
    )
    assert iou(near["box"], seed["box"]) >= 0.5
    extra_truth = [b for b in tx if b["id"] != near["id"]]
    amb = [b for b in oracle["ambiguities"] if b["class"] in ["door", "window"]]
    score = {}
    for mode, values in [
        ("zero", r["zero"]),
        ("one", a["one"]),
        ("reviewed_seed_only", [seed]),
        ("novel_only", a["added"]),
        ("oracle", tx),
    ]:
        hs = [
            i
            for i, v in enumerate(values)
            if v["panel"] == seed["panel"]
            and v["class"] == seed["class"]
            and iou(v["box"], seed["box"]) >= 0.5
        ]
        rest = [v for i, v in enumerate(values) if i not in hs]
        score[mode] = {
            "all": [report(values, tx, t, m) for t in [0.5, 0.75]],
            "excluding_supplied_opening": [
                report(rest, extra_truth, t, m) for t in [0.5, 0.75]
            ],
            "alternative_including_two_uncertain_doors": [
                report(values, tx + amb, t, m) for t in [0.5, 0.75]
            ],
        }
    score["diagnostic_without_propagation"] = [
        report(
            [v for i, v in enumerate(r["zero"]) if i != r["selected"]] + [seed],
            tx,
            t,
            m,
        )
        for t in [0.5, 0.75]
    ]
    classes = {
        c: {
            "truth": sum(t["class"] == c for t in tx),
            "zero": sum(t["class"] == c for t in r["zero"]),
            "one": sum(t["class"] == c for t in a["one"]),
        }
        for c in ("window", "door")
    }
    x, y, x2, y2 = seed["box"]
    px, _, _, pb = json.loads((HERE / "panels.json").read_bytes())["regions"][
        seed["panel"]
    ]
    seed_asset = {
        "source_sheet": r["sheet_sha256"],
        "scope": "reviewed HABS drawing outline, south elevation; local metric coordinates, +X right and +Y up from submitted wall-panel lower left, no wall depth or world registration",
        "class": seed["class"],
        "id": near["id"],
        "rectangle_m": [
            [round((x - px) * m, 6), round((pb - y2) * m, 6)],
            [round((x2 - px) * m, 6), round((pb - y2) * m, 6)],
            [round((x2 - px) * m, 6), round((pb - y) * m, 6)],
            [round((x - px) * m, 6), round((pb - y) * m, 6)],
        ],
        "width_m": (x2 - x) * m,
        "height_m": (y2 - y) * m,
    }
    (HERE / "reviewed-opening.json").write_text(json.dumps(seed_asset, indent=2) + "\n")
    (HERE / "results.json").write_text(
        json.dumps(
            {
                "protocol_sha256": r["protocol_sha256"],
                "request_sha256": a["request_sha256"],
                "one_sha256": digest(HERE / "frozen-one.json"),
                "oracle_sha256": digest(HERE / "oracle.json"),
                "class_counts": classes,
                "per_strategy": score,
                "eligible_seeds": len(r["ranking"]),
                "selected_seed": {
                    "index": r["selected"],
                    "class": seed["class"],
                    "confidence": r["zero"][r["selected"]]["score"],
                    "candidate_uncovered_before_review": r["ranking"][0]["uncovered"],
                    "related_after_review": len(a["raw_template_matches"]),
                    "newly_proposed_after_review": len(a["added"]),
                },
                "effort": {
                    "shared_wall_region_rectangles": 2,
                    "shared_scale_bar_endpoints": 2,
                    "local_manual_opening_boxes_zero_one_oracle": [0, 1, len(tx)],
                    "oracle_ambiguous_areas_logged_separately": len(
                        oracle["ambiguities"]
                    ),
                    "model_forward_passes": 6,
                    "paid_agent_calls": 0,
                },
                "reviewed_opening_asset": seed_asset,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    print(
        [
            (
                k,
                [
                    (
                        s["matched"],
                        s["false_positive"],
                        s["missed"],
                        s["matched_width_mae_m"],
                    )
                    for s in score[k]["all"]
                ],
            )
            for k in ["zero", "one", "reviewed_seed_only", "novel_only", "oracle"]
        ]
    )
    print(
        "conditional",
        [
            (q["matched"], q["false_positive"], q["missed"])
            for q in score["one"]["alternative_including_two_uncertain_doors"]
        ],
    )
    print(seed_asset)


if __name__ == "__main__":
    main()
