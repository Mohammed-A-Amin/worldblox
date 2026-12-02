"""Separate whole-scene matches from scoped evidence of a corresponding wall patch."""

import json
from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageOps
from metadata import HERE, OUT


def features(path, masks, shape):
    src = ImageOps.exif_transpose(Image.open(path)).convert("L")
    src.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    img = np.array(src)
    h, w = img.shape
    scaled = [
        np.round(np.array(p) * [w / shape[0], h / shape[1]]).astype(int) for p in masks
    ]
    mask = np.zeros(img.shape, dtype=np.uint8)
    for p in scaled:
        cv2.fillPoly(mask, [p], 255)
    k, d = cv2.SIFT_create(nfeatures=10000).detectAndCompute(img, None)
    xy = np.array([t.pt for t in k], np.float32)
    keep = (
        mask[
            np.clip(np.rint(xy[:, 1]).astype(int), 0, h - 1),
            np.clip(np.rint(xy[:, 0]).astype(int), 0, w - 1),
        ]
        > 0
    )
    return xy, d, keep


def mutual(a, b):
    if min(len(a), len(b)) < 2:
        return []
    matcher = cv2.BFMatcher()

    def nearest(x, y):
        return {
            (m.queryIdx, m.trainIdx)
            for m, n in matcher.knnMatch(x, y, k=2)
            if m.distance < 0.72 * n.distance
        }

    return sorted(nearest(a, b) & {(j, i) for i, j in nearest(b, a)})


def pair(a, b, modes=("whole_fundamental", "architectural_homography")):
    x, d, m = a
    y, e, n = b
    out = {}
    for which in modes:
        xp, dp, yp, ep = (
            (x, d, y, e) if which == "whole_fundamental" else (x[m], d[m], y[n], e[n])
        )
        ids = mutual(dp, ep)
        row = {"matched_descriptor_pairs": len(ids), "inliers": 0}
        out[which] = row
        if len(ids) < (8 if which == "whole_fundamental" else 4):
            continue
        i, j = np.array(ids).T
        cv2.setRNGSeed(42)
        if which == "whole_fundamental":
            fit, mask = cv2.findFundamentalMat(
                xp[i], yp[j], cv2.USAC_MAGSAC, 1.5, 0.999, 5000
            )
        else:
            fit, mask = cv2.findHomography(
                xp[i], yp[j], cv2.USAC_MAGSAC, 2.0, maxIters=5000, confidence=0.999
            )
        if mask is None or fit is None:
            continue
        yes = mask.ravel().astype(bool)
        xx, yy = xp[i[yes]], yp[j[yes]]
        row["inliers"] = int(yes.sum())
        if len(xx) > 0:
            row["source_xy_span_px"] = np.ptp(xx, axis=0).tolist()
            row["destination_xy_span_px"] = np.ptp(yy, axis=0).tolist()
            if which == "architectural_homography":
                row["inlier_uv_pairs"] = [
                    [p.tolist(), q.tolist()] for p, q in zip(xx, yy)
                ]
    h = out["architectural_homography"]
    out["numeric_same_surface_gate"] = (
        h["inliers"] >= 12
        and min(h["source_xy_span_px"] + h["destination_xy_span_px"]) >= 25
    )
    return out


def main():
    annotation = json.loads((HERE / "photo-audit.json").read_bytes())
    runs = {}
    for group in ("selected", "street"):
        if group == "selected":
            records = json.loads((HERE / "selected-images.json").read_bytes())
            files = [OUT / "originals" / (r["sha1"] + ".jpg") for r in records]
            masks = annotation["sproul_masks"]
            shape = annotation["sproul_display_size"]
        else:
            records = json.loads((HERE / "street-observations.json").read_bytes())
            files = [OUT / "street" / (r["id"] + ".jpg") for r in records]
            masks = annotation["street_masks"]
            shape = annotation["street_display_size"]
        feat = [features(p, m, shape) for p, m in zip(files, masks, strict=True)]
        rows = {
            f"{i},{j}": pair(feat[i], feat[j])
            for i, j in combinations(range(len(feat)), 2)
        }
        result = {"comparisons": rows}
        if group == "street":
            r = json.loads((HERE / "independent-images.json").read_bytes())[0]
            independent = features(
                OUT / "originals" / (r["sha1"] + ".jpg"),
                annotation["independent_masks"],
                annotation["independent_display_size"],
            )
            result["independent_published_photo_diagnostic_only"] = {
                str(i): pair(v, independent) for i, v in enumerate(feat)
            }
        runs[group] = result
    (HERE / "match-results.json").write_text(
        json.dumps(runs, indent=1, sort_keys=True) + "\n"
    )
    for k, r in runs.items():
        print(
            k,
            [
                (
                    i,
                    c["whole_fundamental"]["inliers"],
                    c["architectural_homography"]["inliers"],
                )
                for i, c in r["comparisons"].items()
            ],
        )


if __name__ == "__main__":
    main()
