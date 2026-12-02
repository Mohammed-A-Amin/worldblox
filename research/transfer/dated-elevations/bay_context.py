"""Filter repeated-bay proposals using surrounding facade appearance learned on one sheet."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from repeat_bays import repeat


def facade_samples(image, side, template):
    roi = [side["left"], side["roof_y"], side["right"], side["podium_top_y"]]
    centers = np.asarray(repeat(image, template, roi, 0.60))
    labels = np.array([
        [(a + b) / 2, (c + d) / 2]
        for group in side["groups"] if group.get("subdivide") == 2
        for a, b in group["bays"] for c, d in group["rows"]
    ])
    return centers, labels


def features(image, centers):
    rows = []
    for center in centers:
        patch = cv2.getRectSubPix(image, (61, 27), tuple(center))
        grid = cv2.resize(patch, (20, 9), interpolation=cv2.INTER_AREA).astype(np.float32)
        rows.append(((grid - grid.mean()) / max(grid.std(), 1)).ravel())
    return np.asarray(rows, dtype=np.float32)


def score(centers, labels):
    dist = cdist(centers, labels)
    rows, cols = linear_sum_assignment(np.where(dist <= 5, dist, 1e5))
    hits = int(np.sum(dist[rows, cols] <= 5))
    return {"matched": hits, "extra": len(centers) - hits, "missed": len(labels) - hits}


def fit_rows(centers, evidence, width, height, prefer_count=False):
    """Choose nonoverlapping window pairs along each floor by interval scheduling."""
    remaining = set(range(len(centers)))
    accepted = []
    while remaining:
        first = min(remaining, key=lambda i: centers[i, 1])
        row = sorted((i for i in remaining if centers[i, 1] - centers[first, 1] < height / 2),
                     key=lambda i: centers[i, 0])
        remaining.difference_update(row)
        xs = centers[row, 0]
        best = [(0, 0., [])]
        for pos, index in enumerate(row):
            prev = np.searchsorted(xs[:pos], xs[pos] - width, side="right")
            count, value, path = best[prev]
            take = (count + int(prefer_count), value + np.clip(evidence[index], -1, 1) + 0.5, path + [index])
            best.append(max(best[-1], take, key=lambda item: item[:2]))
        accepted.extend(best[-1][2])
    return centers[accepted]


def run(folder, drawing):
    east, south = drawing["elevations"]
    def load(side):
        return cv2.imread(str(folder / f"p{side['page']}-small.png"), cv2.IMREAD_GRAYSCALE)

    primary = load(east)
    template = primary[173:196, 239:286]
    candidates, truth = facade_samples(primary, east, template)
    classes = (cdist(candidates, truth).min(axis=1) <= 5).astype(np.int32)
    # Ridge regression separates valid pairs from look-alike gaps using east examples.
    train = features(primary, candidates)
    mean = train.mean(axis=0)
    centered = train - mean
    weights = np.linalg.solve(centered.T @ centered + np.eye(train.shape[1]),
                              centered.T @ (classes - classes.mean()))
    results = {}
    for side in (east, south):
        image = load(side)
        centers, labels = facade_samples(image, side, template)
        predicted = (features(image, centers) - mean) @ weights + classes.mean()
        kept = centers[predicted >= 0.5]
        # Repeated floor layouts provide multiple observations of the same bay axis.
        # Only pool columns spanning three distinct candidate floors.
        pooled = predicted.copy()
        for i, (x, _) in enumerate(centers):
            column = np.abs(centers[:, 0] - x) <= 4
            if column.sum() >= 3:
                pooled[i] = (predicted[i] + np.median(predicted[column])) / 2
        stacked = centers[pooled >= 0.5]
        layout = fit_rows(centers, pooled, template.shape[1] * 0.85, template.shape[0])
        dense = fit_rows(centers, pooled, template.shape[1] * 0.85, template.shape[0], prefer_count=True)
        results[side["side"]] = {"baseline": score(centers, labels), "filtered": score(kept, labels),
                                 "stacked": score(stacked, labels), "layout": score(layout, labels), "dense": score(dense, labels), "accepted_centers_px": dense.tolist()}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("drawing", type=Path)
    parser.add_argument("--mesh-record", type=Path)
    args = parser.parse_args()
    drawing = json.loads(args.drawing.read_bytes())
    result = run(args.folder, drawing)
    if args.mesh_record:
        # Width and height are fixed from the east exemplar. Preserve the manually
        # registered facade and all non-paired features for the controlled comparison.
        for side in drawing["elevations"]:
            side["groups"] = [g for g in side["groups"] if g.get("subdivide") != 2]
            for x, y in result[side["side"]]["accepted_centers_px"]:
                side["groups"].append(dict(bays=[[x-22, x+22]], rows=[[y-9, y+9]],
                                           subdivide=2, style="sash"))
        drawing["paired_bay_source"] = "east-trained contextual detector and row layout"
        args.mesh_record.write_text(json.dumps(drawing, indent=2))
    print(json.dumps(result, indent=2))
