"""Evaluate frozen door proposals on the same and separate drawings with exact input receipts."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from drawing_openings import proposals
from PIL import Image
from scipy.optimize import linear_sum_assignment

from worldblox.export import write_json

HERE = Path(__file__).resolve().parent


def overlap(a, b):
    common = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return common / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - common)


def score(preds, truth):
    preds = np.array(preds)
    truth = np.array(truth)
    mat = np.array([[overlap(a, b) for b in truth] for a in preds])
    pairs = []
    if len(preds):
        # Maximize passing match count first and IoU second. Each threshold is evaluated independently.
        for threshold in [0.5, 0.75]:
            assignment = linear_sum_assignment(
                -(100 * (mat >= threshold).astype(float) + mat)
            )
            over = [
                {"pred": int(a), "label": int(b), "iou": mat[a, b]}
                for a, b in zip(*assignment)
                if mat[a, b] >= threshold
            ]
            pairs.append(
                {
                    "threshold": threshold,
                    "matched": len(over),
                    "missed": len(truth) - len(over),
                    "false_positive": len(preds) - len(over),
                    "matches": over,
                }
            )
    else:
        pairs = [
            {
                "threshold": x,
                "matched": 0,
                "missed": len(truth),
                "false_positive": 0,
                "matches": [],
            }
            for x in (0.5, 0.75)
        ]
    return mat, pairs


def evaluate(case):
    path = Path(case["input"])
    g = Image.open(path).convert("L")
    image = cv2.resize(
        np.asarray(g),
        (1300, round(g.height * 1300 / g.width)),
        interpolation=cv2.INTER_AREA,
    )
    preds = np.array(proposals(image, case["panel"]))
    mat, pairs = score(preds, case["truth"])
    return {
        **case,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_px": g.size,
        "normalized_px": [image.shape[1], image.shape[0]],
        "predictions": preds.tolist(),
        "all_iou": mat.tolist(),
        "scores": pairs,
    }


if __name__ == "__main__":
    packet = json.loads((HERE / "layout-controls.json").read_bytes())
    digest = hashlib.sha256((HERE / "drawing_openings.py").read_bytes()).hexdigest()
    assert digest == packet["frozen_detector_sha256"]
    rows = [evaluate(c) for c in packet["cases"]]
    write_json(
        HERE / "layout-results.json",
        {
            "frozen_detector_sha256": digest,
            "input_contract": packet["definition"],
            "cases": rows,
        },
    )
    for r in rows:
        print(
            r["id"],
            len(r["predictions"]),
            len(r["truth"]),
            [
                (q["threshold"], q["matched"], q["false_positive"], q["missed"])
                for q in r["scores"]
            ],
            np.round(r["all_iou"], 2).tolist(),
        )
