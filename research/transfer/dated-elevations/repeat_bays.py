"""Use one rectified two-window example to locate repeated bays on another elevation sheet."""

from pathlib import Path
import sys, json
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def repeat(image, template, roi, threshold):
    candidates = []
    x0, y0, x1, y1 = roi
    for scale in (0.85, 0.925, 1.0, 1.075, 1.15):
        patch = cv2.resize(template, None, fx=scale, fy=scale)
        h, w = patch.shape
        scores = cv2.matchTemplate(image[y0:y1, x0:x1], patch, cv2.TM_CCOEFF_NORMED)
        maxima = (scores == cv2.dilate(scores, np.ones((9, 13), np.uint8))) & (
            scores >= threshold
        )
        for y, x in zip(*np.where(maxima)):
            candidates.append((float(scores[y, x]), x + x0 + w / 2, y + y0 + h / 2))
    keep = []
    for score, x, y in sorted(candidates, reverse=True):
        if all(abs(x - a) > 18 or abs(y - b) > 10 for a, b in keep):
            keep.append((x, y))
    return keep


def trial(folder, record, threshold=0.60):
    e, s = record["elevations"]
    load = lambda side: cv2.imread(
        str(folder / f"p{side['page']}-small.png"), cv2.IMREAD_GRAYSCALE
    )
    primary = load(e)
    # Include a thin strip of surrounding wall so the detector sees the outline.
    patch = primary[173:196, 239:286]
    report = []
    for side in (e, s):
        roi = [side["left"], side["roof_y"], side["right"], side["podium_top_y"]]
        found = repeat(load(side), patch, roi, threshold)
        annotated = [
            [(a + b) / 2, (c + d) / 2]
            for group in side["groups"]
            if group.get("subdivide") == 2
            for a, b in group["bays"]
            for c, d in group["rows"]
        ]
        distances = cdist(annotated, np.asarray(found).reshape(-1, 2))
        # Maximize the number within tolerance before minimizing localization error.
        row, col = linear_sum_assignment(np.where(distances <= 5, distances, 1e5))
        hits = distances[row, col]
        hits = hits[hits <= 5]
        report.append(
            dict(
                side=side["side"],
                drawn_regular_double_bays=len(annotated),
                detections=len(found),
                matched_at_5px=len(hits),
                median_center_error_px=float(np.median(hits)) if len(hits) else None,
            )
        )
    return report


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    record = json.loads(Path(sys.argv[2]).read_bytes())
    if "--calibrate" in sys.argv:
        trials = [
            (t, trial(folder, record, t)[0])
            for t in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
        ]

        def f1(pair):
            row = pair[1]
            return (
                2
                * row["matched_at_5px"]
                / (row["detections"] + row["drawn_regular_double_bays"])
            )

        selected = max(trials, key=f1)[0]
        result = dict(
            east_threshold_sweep=trials,
            selected=selected,
            evaluation=trial(folder, record, selected),
        )
    else:
        result = trial(folder, record)
    print(json.dumps(result, indent=2))
