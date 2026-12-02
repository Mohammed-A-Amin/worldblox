"""Validate the central four bay envelopes in the architect's 1919 exterior photograph."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Point, Polygon, box
from scipy.optimize import linear_sum_assignment
from archival_scale import HERE


def audit(target):
    info = json.loads((HERE / "archival-1919-probes.json").read_bytes())
    results = {}
    ref = json.loads((HERE / "proposals.json").read_bytes())["views"]
    archive = np.asarray(Image.open(target).convert("L"))
    sift = cv2.SIFT_create(nfeatures=8000)
    histkeys, histdes = sift.detectAndCompute(archive, None)
    for k in ["hilgard-3", "hilgard-4"]:
        v = ref[k]
        path = Path(".cache/construction-photos") / (v["image_digest"] + ".jpg")
        assert hashlib.sha1(path.read_bytes()).hexdigest() == v["image_digest"]
        src = Image.open(path).convert("L")
        src.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        src = np.asarray(src)
        mask = np.full(src.shape, 255, dtype=np.uint8)
        for row in v["full"]:
            l, t, r, b = np.rint(row["box"]).astype(int)
            cv2.rectangle(mask, (l, t), (r, b), 0, -1)
        keys, des = sift.detectAndCompute(src, mask)
        m = cv2.BFMatcher()

        def good(a, b):
            return {
                (x.queryIdx, x.trainIdx)
                for x, y in m.knnMatch(a, b, k=2)
                if x.distance < 0.75 * y.distance
            }

        pairs = sorted(good(des, histdes) & {(j, i) for i, j in good(histdes, des)})
        a = np.array([keys[i].pt for i, j in pairs], dtype=np.float32)
        b = np.array([histkeys[j].pt for i, j in pairs], dtype=np.float32)
        rec = {"mutual_ties": len(a), "graded": False}
        results[k] = rec
        if len(a) < 4:
            continue
        cv2.setRNGSeed(730)
        H, mask = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
        if H is None:
            continue
        ix = mask[:, 0].astype(bool)
        span = np.ptp(b[ix], axis=0)
        rec.update(
            registration_inliers=int(ix.sum()),
            historic_xy_span_px=span.tolist(),
            p90_inlier_reprojection_px=float(
                np.quantile(
                    np.linalg.norm(
                        cv2.perspectiveTransform(a[ix, None], H)[:, 0] - b[ix], axis=1
                    ),
                    0.9,
                )
            ),
        )
        if ix.sum() < 20 or any(span < np.array(archive.shape[::-1]) * [0.3, 0.2]):
            continue
        polys = []
        for det in v["full"]:
            l, t, r, d = det["box"]
            q = cv2.perspectiveTransform(
                np.array([[[l, t], [r, t], [r, d], [l, d]]]), H
            )[0]
            polys.append(Polygon(q).buffer(0))
        refboxes = [box(*b) for b in info["positive_xyxy"]]
        iou = np.array(
            [
                [p.intersection(g).area / p.union(g).area for g in refboxes]
                for p in polys
            ]
        )
        a, b = linear_sum_assignment(-((iou >= 0.5) * (8 + iou)))
        matched = [
            float(iou[i, j]) for i, j in zip(a, b, strict=True) if iou[i, j] >= 0.5
        ]
        rec.update(
            graded=True,
            correct_reference_boxes=len(matched),
            labeled_boxes=len(refboxes),
            matched_iou=matched,
            solid_hits=sum(
                any(poly.covers(Point(pt)) for poly in polys)
                for pt in info["solid_probes"]
            ),
            solid_total=len(info["solid_probes"]),
        )
    return {
        "surfaces": results,
        "archival_raster_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "probes_sha256": hashlib.sha256(
            (HERE / "archival-1919-probes.json").read_bytes()
        ).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(audit(a.target), indent=2, sort_keys=True) + "\n")
