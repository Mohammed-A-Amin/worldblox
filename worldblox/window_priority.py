"""Rank the four overlapping facade crops using only pixels and full-frame detections."""

import numpy as np
from PIL import Image

FEATURES = [
    "bottom",
    "right",
    "quadrant_anchor_count",
    "quadrant_small_anchor_count",
    "quadrant_mean_confidence",
    "quadrant_covered",
    "unique_anchor_count",
    "unique_small_anchor_count",
    "unique_mean_confidence",
    "unique_covered",
    "quadrant_vertical_change",
    "quadrant_horizontal_change",
    "quadrant_contrast",
    "unique_vertical_change",
    "unique_horizontal_change",
    "unique_contrast",
]


def crop_features(img, full_boxes, frame_size):
    # Features use only the full frame and full-frame detections including on first use.
    im = (
        np.asarray(
            img.convert("L").resize((160, 160), Image.Resampling.BILINEAR), dtype=float
        )
        / 255
    )
    boxes = full_boxes
    size = np.tile(frame_size, 2)
    rect = np.array([b["box"] for b in boxes], dtype=float).reshape(-1, 4) / size
    score = np.array([b["score"] for b in boxes])
    mid = (rect[:, :2] + rect[:, 2:]) / 2

    def anchors(region):
        x, y, X, Y = region
        use = (mid[:, 0] >= x) & (mid[:, 0] < X) & (mid[:, 1] >= y) & (mid[:, 1] < Y)
        b = rect[use]
        h = b[:, 3] - b[:, 1]
        return [
            np.log1p(len(b)),
            np.log1p((h < 0.12).sum()),
            score[use].mean() if use.any() else 0,
            np.clip(
                np.prod(b[:, 2:] - b[:, :2], axis=1).sum() / ((X - x) * (Y - y)), 0, 1
            ),
        ]

    def gradient(region):
        x, y, X, Y = np.rint(np.array(region) * 160).astype(int)
        area = im[y:Y, x:X]
        return [np.abs(np.diff(area, axis=ax)).mean() for ax in (1, 0)] + [area.std()]

    rows = []
    for bottom, right in ((0, 0), (0, 1), (1, 0), (1, 1)):
        quad = (
            0.375 * right,
            0.375 * bottom,
            0.375 * right + 0.625,
            0.375 * bottom + 0.625,
        )
        inner = (
            0.625 * right,
            0.625 * bottom,
            0.625 * right + 0.375,
            0.625 * bottom + 0.375,
        )
        rows.append(
            [
                bottom,
                right,
                *anchors(quad),
                *anchors(inner),
                *gradient(quad),
                *gradient(inner),
            ]
        )
    return np.array(rows)


def crop_benefits(features, model):
    if model["features"] != FEATURES:
        raise ValueError("Window crop model expects different descriptors")
    scale = np.asarray(model["scale"])
    if not np.all(scale > 0):
        raise ValueError("Invalid window crop descriptor scales")
    return (features - model["mean"]) / scale @ model["coef"] + model["offset"]


def skip_crop(image, full_boxes, frame_size, model):
    """Return the zero-based index to skip in top-left, top-right, bottom-left, bottom-right order."""
    predicted = crop_benefits(crop_features(image, full_boxes, frame_size), model)
    return int(np.argmin(predicted))
