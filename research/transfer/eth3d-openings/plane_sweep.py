"""Compare sparse and facade-aligned photometric plane estimates on the same source boxes."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box

from fit import DATA, HERE, cameras, fit, lift, plane, project, ties, write_mesh


def corners(bounds):
    x, y, X, Y = bounds
    return np.array([[x, y], [X, y], [X, Y], [x, Y]], dtype=float)


def dominant_vertical_plane(xyz, pixels, bounds):
    mask = np.zeros(len(xyz), dtype=bool)
    for bounds_row in bounds:
        center = (bounds_row[:2] + bounds_row[2:]) / 2
        rel = (pixels - center) / (bounds_row[2:] - bounds_row[:2])
        mask |= (abs(rel) <= 0.85).all(1) & (abs(rel) >= 0.38).any(1)
    return fit_vertical_plane(xyz[mask])


def fit_vertical_plane(points):
    """Fit an upright plane to construction-only points with fixed RANSAC gates."""
    if len(points) < 12:
        return None
    rng = np.random.default_rng(1810)
    best = np.array([], dtype=int)
    for _ in range(700):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        size = np.linalg.norm(normal)
        if size < 1e-4 or abs(normal[2]) / size > np.sin(np.deg2rad(15)):
            continue
        normal /= size
        ix = np.flatnonzero(abs((points - a) @ normal) < 0.10)
        if len(ix) > len(best):
            best = ix
    if len(best) < 12:
        return None
    inliers = points[best]
    center = np.mean(inliers, axis=0)
    _, _, v = np.linalg.svd(inliers - center, full_matrices=False)
    normal = v[-1]
    return (
        normal,
        center,
        {
            "ring_points": len(points),
            "plane_inliers": len(best),
            "normal": normal.tolist(),
            "center": center.tolist(),
        },
    )


def patch_pixels(image, bounds):
    x, y, X, Y = bounds
    w, h = X - x, Y - y
    center = np.array([(x + X) / 2, (y + Y) / 2])
    xx, yy = np.meshgrid(np.linspace(-0.8, 0.8, 13), np.linspace(-0.8, 0.8, 15))
    normalized = np.stack([xx, yy], axis=-1).reshape(-1, 2)
    positions = np.rint(
        center + normalized[(abs(normalized) >= 0.48).any(1)] * [w, h]
    ).astype(int)
    dx, dy = np.meshgrid(np.arange(-5, 6), np.arange(-5, 6))
    xy = positions[:, None, :] + np.stack([dx, dy], axis=-1).reshape(1, -1, 2)
    H, W = image.shape
    xy = xy[((xy >= 0) & (xy < [W, H])).all(axis=(1, 2))]
    values = image[xy[:, :, 1], xy[:, :, 0]].astype(float)
    valid = values.std(axis=1) >= 8
    return xy[valid].astype(np.float32), values[valid]


def peer_check(quad, peer, peer_boxes, used):
    uv, depth = project(peer["P"], quad)
    if depth.min() <= 0:
        return None, {"visible_fraction": 0.0}
    poly = Polygon(uv)
    area = poly.intersection(box(0, 0, *peer_boxes["size"]))
    fraction = area.area / poly.area
    detail = {"visible_fraction": float(fraction)}
    if fraction < 0.40:
        return None, detail
    overlaps = [
        (
            area.intersection(box(*row["box"])).area
            / area.union(box(*row["box"])).area,
            j,
        )
        for j, row in enumerate(peer_boxes["windows"])
        if j not in used
    ]
    overlap, j = max(overlaps, default=(0.0, -1))
    detail.update(peer_index=j, visible_iou=float(overlap))
    return uv, detail


def patch_scores(uv, reference_corners, patches, reference_intensity, peer_image):
    transform = cv2.getPerspectiveTransform(
        reference_corners.astype("f4"), uv.astype("f4")
    )
    dest = cv2.perspectiveTransform(patches, transform)
    H, W = peer_image.shape
    valid = ((dest >= 0) & (dest < [W - 1, H - 1])).all(axis=(1, 2))
    if not valid.any():
        return None
    at = dest[valid]
    observed = cv2.remap(peer_image, at[:, :, 0], at[:, :, 1], cv2.INTER_LINEAR).astype(
        float
    )
    textured = observed.std(axis=1) >= 8
    if textured.sum() < 4:
        return None
    vals = reference_intensity[valid][textured]
    observed = observed[textured]
    vals -= vals.mean(axis=1, keepdims=True)
    observed -= observed.mean(axis=1, keepdims=True)
    corr = (vals * observed).sum(1) / (
        np.linalg.norm(vals, axis=1) * np.linalg.norm(observed, axis=1)
    )
    loc = patches[valid][textured].mean(axis=1)
    if (np.ptp(loc, axis=0) < 0.25 * np.ptp(reference_corners, axis=0)).any():
        return None
    return {"median_zncc": float(np.median(corr)), "textured_patches": int(len(corr))}


def candidate(
    center,
    normal,
    offset,
    reference_corners,
    source,
    names,
    cams,
    boxes,
    used,
    images=None,
    patches=None,
    values=None,
):
    q = lift(reference_corners, cams[source], normal, center + normal * offset)
    if q is None:
        return None
    peers = {}
    scores = []
    for peer in names[1:]:
        uv, detail = peer_check(q, cams[peer], boxes[peer], used[peer])
        peers[peer] = detail
        if uv is None:
            continue
        if detail["visible_iou"] < 0.42:
            return None
        if images is not None:
            corr = patch_scores(uv, reference_corners, patches, values, images[peer])
            if corr is None or corr["median_zncc"] < 0.65:
                return None
            detail.update(corr)
            scores.append(corr["median_zncc"])
        else:
            scores.append(detail["visible_iou"])
    if not scores:
        return None
    return min(scores), offset, q, peers


def reconstruct(observations, method, split_path):
    names = json.loads(split_path.read_bytes())["construction"]
    if set(observations) != set(names):
        raise ValueError("Only original construction frames are permitted")
    cams = cameras(names, {k: observations[k]["size"] for k in names})
    xyz, pairs = ties(names, cams, observations)
    baseline = (
        fit(observations, split_path, (xyz, pairs)) if method == "selective" else None
    )
    source = names[0]
    uv, depth = project(cams[source]["P"], xyz)
    xyz, uv = xyz[depth > 0], uv[depth > 0]
    bounds = [np.array(x["box"]) for x in observations[source]["windows"]]
    out = {
        "construction_views": names,
        "triangulation": pairs,
        "method": method,
        "attempts": [],
        "openings": [],
    }
    locked = set()
    if baseline is not None:
        out["openings"] = list(baseline["openings"])
        locked = {r["source_index"] for r in baseline["openings"]}
        out["sparse_attempts"] = baseline["attempts"]
    images = {}
    if method in ("shared-visible", "sweep", "selective"):
        prior = dominant_vertical_plane(xyz, uv, bounds)
        if prior is None:
            out["skip_reason"] = "no_supported_shared_vertical_plane"
            return out
        n, ctr, out["shared_prior"] = prior
        for name in names if method in ("sweep", "selective") else []:
            image = Image.open(DATA / "images/dslr_images_undistorted" / name).convert(
                "L"
            )
            image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
            images[name] = np.asarray(image)
    used = {p: set() for p in names[1:]}
    for confirmed in out["openings"]:
        for peer, index in confirmed["peer_box_indices"].items():
            used[peer].add(index)
    rng = np.random.default_rng(1810)
    for j, b in enumerate(bounds):
        entry = {"source_index": j, "source_box": b.tolist()}
        out["attempts"].append(entry)
        if j in locked:
            entry["status"] = "kept_sparse"
            continue
        quad_px = corners(b)
        if method in ("sweep", "selective"):
            patches, values = patch_pixels(images[source], b)
            entry["reference_textured_patches"] = len(values)
            if len(values) < 4:
                entry["status"] = "insufficient_reference_texture"
                continue
            candidates = [
                candidate(
                    ctr,
                    n,
                    float(off),
                    quad_px,
                    source,
                    names,
                    cams,
                    observations,
                    used,
                    images,
                    patches,
                    values,
                )
                for off in np.linspace(-0.6, 0.6, 41)
            ]
        elif method == "shared-visible":
            candidates = [
                candidate(ctr, n, 0.0, quad_px, source, names, cams, observations, used)
            ]
        else:
            model = plane(xyz, uv, b, rng)
            if model is None:
                entry["status"] = "insufficient_plane_support"
                continue
            n, ctr, entry["plane"] = model
            candidates = [
                candidate(ctr, n, 0.0, quad_px, source, names, cams, observations, used)
            ]
        valid = sorted(
            (item for item in candidates if item is not None),
            key=lambda r: (-r[0], abs(r[1])),
        )
        entry["valid_hypotheses"] = len(valid)
        if not valid:
            entry["status"] = "no_visible_semantic_or_texture_consensus"
            continue
        score, offset, q, peers = valid[0]
        entry.update(selected_offset_m=offset, score=score, peers=peers)
        if method in ("sweep", "selective"):
            competing = [r[0] for r in valid if abs(r[1] - offset) >= 0.15 - 1e-9]
            entry["best_distant_competitor"] = max(competing, default=None)
            if competing and score - max(competing) < 0.015:
                entry["status"] = "ambiguous_plane_depth"
                continue
        entry["status"] = "accepted"
        linked = {k: r["peer_index"] for k, r in peers.items() if "peer_index" in r}
        for k, index in linked.items():
            used[k].add(index)
        out["openings"].append(
            {
                "source_index": j,
                "peer_box_indices": linked,
                "corners_m": q.tolist(),
                "plane_normal": n.tolist(),
                "width_m": float(np.linalg.norm(q[1] - q[0])),
                "height_m": float(np.linalg.norm(q[3] - q[0])),
            }
        )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument(
        "--method",
        choices=("sparse-visible", "shared-visible", "sweep", "selective"),
        required=True,
    )
    ap.add_argument("--geometry", type=Path, required=True)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=HERE / "split.json")
    args = ap.parse_args()
    result = reconstruct(json.loads(args.boxes.read_bytes()), args.method, args.split)
    result["construction_boxes_sha256"] = hashlib.sha256(
        args.boxes.read_bytes()
    ).hexdigest()
    write_mesh(result, args.mesh)
    args.geometry.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
