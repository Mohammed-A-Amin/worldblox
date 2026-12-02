"""Score window boxes only where there are observations and check transfer between views."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon
from shapely.geometry import box as rectangle


def contains(bounds, point):
    return bounds[0] <= point[0] <= bounds[2] and bounds[1] <= point[1] <= bounds[3]


def center(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def iou(a, b):
    overlap = a.intersection(b).area
    return overlap / (a.area + b.area - overlap) if overlap else 0.0


def matches(overlap, threshold):
    # Prioritize maximum matching count, then largest sum of IoU within that count.
    allowed = overlap >= threshold
    rewards = allowed * (min(overlap.shape, default=0) + 1 + overlap)
    a, b = linear_sum_assignment(-rewards)
    return [(int(i), int(j)) for i, j in zip(a, b) if allowed[i, j]]


def boxes_in_region(pred, labels):
    region = labels["region"]
    ignore = labels["ignore"]
    return [
        x["box"]
        for x in pred
        if contains(region, center(x["box"]))
        and not any(contains(b, center(x["box"])) for b in ignore)
    ]


def measure(pred, labels):
    boxes = boxes_in_region(pred, labels)
    truth = labels["windows"]
    overlap = np.array(
        [[iou(rectangle(*a), rectangle(*b)) for b in truth] for a in boxes]
    ).reshape(len(boxes), len(truth))
    pairs = matches(overlap, 0.5)
    offsets = [
        float(np.linalg.norm(center(boxes[i]) - center(truth[j]))) for i, j in pairs
    ]
    return {
        "proposed_in_region": len(boxes),
        "reference_windows": len(truth),
        "matches_at_0_5": len(pairs),
        "precision": len(pairs) / len(boxes) if boxes else None,
        "recall": len(pairs) / len(truth) if truth else None,
        "matched_ious": [float(overlap[i, j]) for i, j in pairs],
        "matched_center_errors_px": offsets,
    }


def view_transform(labels):
    det = cv2.SIFT_create()
    kp = []
    des = []
    for k in ("hilgard-3", "hilgard-4"):
        sha = labels[k]["sha1"]
        p = Path(".cache/construction-photos") / (sha + ".jpg")
        if hashlib.sha1(p.read_bytes()).hexdigest() != sha:
            raise ValueError("Construction image mismatch")
        im = Image.open(p).convert("RGB")
        im.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        keypoints, features = det.detectAndCompute(
            cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY), None
        )
        kp.append(keypoints)
        des.append(features)
    pairs = cv2.BFMatcher().knnMatch(des[0], des[1], k=2)
    good = [m for m, n in pairs if m.distance < 0.7 * n.distance]
    src = np.float32([kp[0][m.queryIdx].pt for m in good])
    dst = np.float32([kp[1][m.trainIdx].pt for m in good])
    cv2.setRNGSeed(731)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None, {"status": "unregistered"}
    yes = mask.ravel().astype(bool)
    err = np.linalg.norm(
        cv2.perspectiveTransform(src[yes, None, :], H)[:, 0] - dst[yes], axis=1
    )
    span = float(np.ptp(src[yes, 0]))
    p90 = float(np.quantile(err, 0.9))
    verified = yes.sum() >= 20 and p90 <= 3 and span >= 350
    return H if verified else None, {
        "status": "registered" if verified else "unregistered",
        "matches": len(good),
        "inliers": int(yes.sum()),
        "p90_reprojection_px": p90,
        "span_in_source_px": span,
        "H": H.tolist(),
    }


def cross_view(a, b, H):
    if H is None:
        return [], [], []

    def warp(bb):
        corners = np.float32(
            [[bb[0], bb[1]], [bb[2], bb[1]], [bb[2], bb[3]], [bb[0], bb[3]]]
        )
        points = cv2.perspectiveTransform(corners[None], H)[0]
        return Polygon(points).buffer(0)

    overlap = np.array(
        [[iou(warp(p["box"]), rectangle(*q["box"])) for q in b] for p in a]
    ).reshape(len(a), len(b))
    pairs = matches(overlap, 0.42)
    correspondences = [
        {
            "hilgard_3_xyxy": a[i]["box"],
            "hilgard_4_xyxy": b[j]["box"],
            "iou_after_warp": float(overlap[i, j]),
        }
        for i, j in pairs
    ]
    return [a[i] for i, _ in pairs], [b[j] for _, j in pairs], correspondences


def sparse_probes(proposals, ref):
    boxes = [p["box"] for p in proposals]
    result = {}
    for category in (
        "facade_window_glass_px",
        "dormer_glass_px",
        "solid_wall_or_roof_px",
    ):
        probes = ref[category]
        covers = np.array(
            [[contains(b, pt) for pt in probes] for b in boxes], dtype=float
        ).reshape(len(boxes), len(probes))
        result[category] = {
            "points": len(probes),
            "covered": int(np.any(covers > 0, axis=0).sum()),
            "unique_assignments": len(matches(covers, 1)),
        }
    return result


def evaluate(proposals, labels):
    source = json.loads(
        Path("research/berkeley/south-hall/heldout-2018.json").read_bytes()
    )
    views = proposals["views"]
    for name, lab in labels.items():
        if views[name]["image_digest"] != lab["sha1"]:
            raise ValueError("Detector and audit image mismatch")
    if (
        views["south-2018"]["image_digest"] != source["original_sha256"]
        or views["south-2018"]["size"] != source["image_size_px"]
    ):
        raise ValueError("South Hall independent photo mismatch")
    H, reg = view_transform(labels)
    out = {}
    for approach in ("full", "full_and_crops"):
        selected = {name: views[name][approach] for name in labels}
        local = {name: measure(p, labels[name]) for name, p in selected.items()}
        a, b, correspondences = cross_view(
            selected["hilgard-3"], selected["hilgard-4"], H
        )
        out[approach] = {
            "single_view": local,
            "cross_view": {
                "accepted_pairs": len(a),
                "correspondences": correspondences,
                "hilgard-3": measure(a, labels["hilgard-3"]),
                "hilgard-4": measure(b, labels["hilgard-4"]),
            },
            "south_2018_sparse_probes": sparse_probes(
                views["south-2018"][approach], source
            ),
        }
    return {"registration": reg, "comparisons": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = Path(__file__).with_name("labels.json")
    result = evaluate(
        json.loads(args.proposals.read_bytes()),
        json.loads(labels.read_bytes())["views"],
    )
    result["inputs_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (args.proposals, labels)
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
