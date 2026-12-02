"""Estimate bay bounds from two glazed strips in a registered color elevation."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing
from scipy.spatial.distance import cdist


def spans(mask):
    padded = np.r_[False, mask, False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(a, b) for a, b in edges.reshape(-1, 2)]


def measure(color, center):
    x, y = np.rint(center).astype(int)
    x0, y0 = max(0, x - 34), max(0, y - 15)
    region = color[y0:y + 16, x0:x + 35]
    # These drawings distinguish glazing by its cooler tint against warm masonry.
    tint = region[..., 2] - region[..., 0]
    profile = np.mean(tint[6:-6], axis=0)
    runs = [(a, b) for a, b in spans(binary_closing(profile > 1, structure=np.ones(3)))
            if 9 <= b - a <= 26]
    pairs = [(a, d) for (a, b), (c, d) in zip(runs, runs[1:])
             if 2 <= c - b <= 14 and abs(x0 + (a + d) / 2 - x) <= 7]
    if not pairs:
        return None
    a, d = min(pairs, key=lambda pair: abs(x0 + sum(pair) / 2 - x))
    rows = spans(binary_closing(tint[:, a:d].mean(axis=1) > 1, structure=np.ones(3)))
    rows = [(top, bottom) for top, bottom in rows if top <= y-y0 < bottom and 9 <= bottom-top <= 27]
    if not rows:
        return None
    top, bottom = rows[0]
    return np.array([x0 + a, x0 + d, y0 + top, y0 + bottom], dtype=float)


def run(source, record, matches):
    east = record["elevations"][0]
    def image(side):
        return np.asarray(Image.open(source / f"p{side['page']}-small.png").convert("RGB"), dtype=float)
    rectangles = np.asarray([[a,b,c,d] for g in east["groups"] if g.get("subdivide") == 2
                             for a,b in g["bays"] for c,d in g["rows"]])
    truth = np.stack((rectangles[:,:2].mean(axis=1), rectangles[:,2:].mean(axis=1)), axis=1)
    detected = matches[east["side"]]["accepted_centers_px"]
    distances = cdist(detected, truth)
    offsets = []
    east_image = image(east)
    for center, dist in zip(detected, distances):
        bounds = measure(east_image, center)
        if bounds is not None and dist.min() <= 5:
            offsets.append(rectangles[dist.argmin()] - bounds)
    correction = np.median(offsets, axis=0)
    report = {"east_training_examples": len(offsets), "bound_correction_px": correction.tolist(), "facades": {}}
    for side in record["elevations"]:
        pixels = image(side)
        side["groups"] = [g for g in side["groups"] if g.get("subdivide") != 2]
        centers = matches[side["side"]]["accepted_centers_px"]
        measured = 0
        for x,y in centers:
            bounds = measure(pixels, (x,y))
            if bounds is None:
                a,b,c,d = x-22,x+22,y-9,y+9
            else:
                a,b,c,d = bounds + correction
                measured += 1
            side["groups"].append(dict(bays=[[a,b]],rows=[[c,d]],subdivide=2,style="sash"))
        report["facades"][side["side"]] = {"measured":measured, "fallback":len(centers)-measured}
    record["paired_bay_source"] = "contextual detector with two-strip glazing edge fit"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","drawing","matches","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    record = json.loads(args.drawing.read_bytes())
    print(json.dumps(run(args.source, record, json.loads(args.matches.read_bytes())), indent=2))
    args.output.write_text(json.dumps(record, indent=2))
