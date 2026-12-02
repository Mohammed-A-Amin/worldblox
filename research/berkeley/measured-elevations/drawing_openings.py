"""Propose rectangular doorway envelopes near one elevation's identified floor level."""

import cv2
import numpy as np
from scipy import ndimage


def runs(mask):
    labels, total = ndimage.label(mask)
    return [np.flatnonzero(labels == k) for k in range(1, total + 1)]


def proposals(image, panel):
    x0, y0, x1, floor = panel
    scale = 320 / (floor - y0)
    crop = cv2.resize(
        image[y0 : floor + 1, x0:x1],
        (round((x1 - x0) * scale), 320),
        interpolation=cv2.INTER_AREA,
    )
    ink = (crop < 205).astype("uint8")
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 96), np.uint8))
    remains = ink & ~horizontal
    profile = ndimage.gaussian_filter1d(remains[269:312].mean(axis=0), 2)
    # Long horizontal molding strokes carry almost no information about the doorway footprint.
    # Dense jamb and panel strokes in the lowest part of the wall provide the candidate x interval.
    groups = runs(ndimage.binary_closing(profile > 0.18, structure=np.ones(9)))
    result = []
    for xs in groups:
        width = len(xs)
        left, right = xs[0], xs[-1] + 1
        mid = (left + right) / 2
        if width < 14 or width > 150 or min(mid, len(profile) - mid) < 40:
            continue
        row = ndimage.gaussian_filter1d(remains[:, left:right].mean(axis=1), 2)
        level = np.median(row[269:312])
        ink_band = ndimage.binary_closing(
            row > max(0.08, level * 0.60), structure=np.ones(8)
        )
        bands = [g for g in runs(ink_band) if g[0] < 292 and g[-1] >= 300]
        if not bands:
            continue
        top = bands[0][0]
        height = 320 - top
        if not 38 <= height <= 250 or not 0.65 <= height / width <= 5:
            continue
        # Remove jamb ornament / lintel framing when estimating the clear opening from dense strokes.
        result.append(
            [
                float(x0 + (left + 0.15 * width) / scale),
                float(y0 + (top + 0.12 * height) / scale),
                float(x0 + (right - 0.15 * width) / scale),
                float(floor),
            ]
        )
    return result
