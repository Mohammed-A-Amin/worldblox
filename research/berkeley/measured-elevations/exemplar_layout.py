"""Use exactly one traced doorway per building, then search for other appearances at compatible floor levels."""

import json

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter
from score_layout import HERE, overlap, score

from worldblox.export import write_json


def load(row):
    im = Image.open(row["input"]).convert("L")
    return cv2.resize(
        np.asarray(im),
        (1300, round(im.height * 1300 / im.width)),
        interpolation=cv2.INTER_AREA,
    )


def predict(seed, target):
    # All constants fixed from engineering judgement. Each panel is manually identified; no target labels enter search.
    im = load(target)
    ex = load(seed)
    panel = seed["panel"]
    x, y, r, b = map(round, seed["truth"][0])
    template = ex[y:b, x:r]
    width = r - x
    height = b - y
    tx, ty, tr, tb = target["panel"]
    ratio = (tb - ty) / (panel[3] - panel[1])
    proposals = []
    for adjustment in [0.8, 1, 1.2]:
        w, h = round(width * ratio * adjustment), round(height * ratio * adjustment)
        if w < 3 or h < 4 or tr - tx < w:
            continue
        a = max(0, round(tb - h - 0.12 * (tb - ty)))
        d = min(im.shape[0], round(tb + 0.12 * (tb - ty)))
        strip = im[a:d, tx:tr]
        t = cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA)
        if strip.shape[0] < h:
            continue
        for flipped in (False, True):
            z = cv2.matchTemplate(
                strip, cv2.flip(t, 1) if flipped else t, cv2.TM_CCOEFF_NORMED
            )
            maxima = maximum_filter(z, size=(max(3, h // 3), max(3, w // 2)))
            for yy, xx in np.argwhere((z >= 0.60) & (z == maxima)):
                proposals.append(
                    (
                        float(z[yy, xx]),
                        [
                            float(tx + xx),
                            float(a + yy),
                            float(tx + xx + w),
                            float(a + yy + h),
                        ],
                    )
                )
    kept = []
    for conf, bb in sorted(proposals, key=lambda r: -r[0]):
        if all(overlap(np.array(bb), np.array(k["box"])) <= 0.3 for k in kept):
            kept.append({"score": conf, "box": bb})
    return kept


if __name__ == "__main__":
    cases = json.loads((HERE / "layout-controls.json").read_bytes())["cases"]
    byid = {c["id"]: c for c in cases}
    nn = json.loads((HERE / "layout-vision-results.json").read_bytes())
    by_net = {q["sheet_panel"]: q["single_panel"]["door_boxes"] for q in nn["scored"]}
    results = []
    for c in cases:
        seed = byid["theatre312" if c["id"].startswith("theatre") else "muir_north"]
        props = predict(seed, c)
        truth = c["truth"]
        boxes = [x["box"] for x in props]
        nets = by_net[c["id"]]
        known = c["id"] == seed["id"]
        # Remove exemplar and its own detection when reporting unseen-door accuracy, but report both costs.
        if known:
            truth = truth[1:]
            boxes = [
                b
                for b in boxes
                if overlap(np.array(b), np.array(seed["truth"][0])) < 0.5
            ]
            nets = [
                b
                for b in nets
                if overlap(np.array(b), np.array(seed["truth"][0])) < 0.5
            ]
        combo = nets + [
            b
            for b in boxes
            if all(overlap(np.array(b), np.array(q)) < 0.5 for q in nets)
        ]
        _, exp = score(boxes, truth)
        _, fused = score(combo, truth)
        results.append(
            {
                "panel": c["id"],
                "seed": seed["id"],
                "excluded_seed_from_grade": known,
                "candidate_template_matches": props,
                "held_back_truth": truth,
                "template_scores": exp,
                "combined_scores": fused,
            }
        )
        print(
            c["id"],
            [
                (x[0]["matched"], x[0]["missed"], x[0]["false_positive"])
                for x in [exp, fused]
            ],
        )
    write_json(
        HERE / "layout-exemplar-results.json",
        {
            "threshold": 0.60,
            "scales_relative_to_floor_band": [0.8, 1, 1.2],
            "horizontal_flips": [False, True],
            "paid_calls": 0,
            "site_exemplars": 2,
            "results": results,
        },
    )
