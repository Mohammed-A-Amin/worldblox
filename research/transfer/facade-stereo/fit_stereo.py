"""Triangulate upright opening frames through image lines measured in multiple calibrated cameras."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "eth3d-openings"
sys.path.insert(0, str(PREVIOUS))
from fit import DATA, cameras, project, write_mesh


def normalize(x):
    return x / np.linalg.norm(x)


def frame_prior(quad, normal):
    up = np.array([0.0, 0.0, 1.0])
    right = normalize(np.cross(up, normal))
    if right @ (quad[1] - quad[0]) < 0:
        right = -right
    front = normalize(np.cross(right, up))
    if front @ normal < 0:
        front = -front
    center = quad.mean(0)
    local = (quad - center) @ np.stack([right, up], axis=1)
    dims = np.array(
        [
            local[[0, 3], 0].mean(),
            local[[1, 2], 0].mean(),
            local[[0, 1], 1].mean(),
            local[[2, 3], 1].mean(),
            0.0,
        ]
    )
    return center, right, up, front, dims


def rectangle(params, axes):
    center, right, up, front, _ = axes
    l, r, t, b, d = params
    return (
        center
        + np.array([l, r, r, l])[:, None] * right
        + np.array([t, t, b, b])[:, None] * up
        + d * front
    )


def detect_segments(path, size):
    gray = Image.open(path).convert("L")
    gray.thumbnail(tuple(size), Image.Resampling.LANCZOS)
    raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(np.asarray(gray))[0]
    if raw is None:
        return np.empty((0, 2, 2))
    return raw.reshape(-1, 2, 2).astype(float)


def observe(q, segments, size):
    width, height = size
    shortest = min(np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1))
    tolerance = max(5.0, 0.16 * shortest)
    result = {}
    for side in range(4):
        a, b = q[[side, (side + 1) % 4]]
        axis = normalize(b - a)
        perp = np.array([-axis[1], axis[0]])
        segment_vector = segments[:, 1] - segments[:, 0]
        lengths = np.linalg.norm(segment_vector, axis=1)
        cosine = np.clip(abs(segment_vector @ axis) / np.maximum(lengths, 1e-6), 0, 1)
        angle = np.rad2deg(np.arccos(cosine))
        normal_distance = abs((segments.mean(1) - a) @ perp)
        along = (segments - a) @ axis
        edge_length = np.linalg.norm(b - a)
        start = np.maximum(0, along.min(1))
        end = np.minimum(edge_length, along.max(1))
        overlap = np.maximum(0, end - start) / edge_length
        margin = 4
        mid = (a + b) / 2
        if not (margin < mid[0] < width - margin and margin < mid[1] < height - margin):
            continue
        ok = (angle <= 14) & (normal_distance <= tolerance) & (overlap >= 0.32)
        if not ok.any():
            continue
        score = overlap - 0.45 * normal_distance / tolerance - 0.25 * angle / 14
        i = np.argmax(np.where(ok, score, -np.inf))
        line = np.cross(np.append(segments[i, 0], 1), np.append(segments[i, 1], 1))
        result[side] = {
            "line": (line / np.linalg.norm(line[:2])).tolist(),
            "segment": segments[i].tolist(),
            "overlap": float(overlap[i]),
            "offset_px": float(normal_distance[i]),
        }
    return result


def solve(axes, views, cams, lock_depth):
    base = axes[-1]
    obs = [
        (k, i, np.array(row["line"]))
        for k, rs in views.items()
        for i, row in rs.items()
    ]
    counts = [sum(side == i for _, side, _ in obs) for i in range(4)]
    receipt = {"edge_view_counts": counts}
    if min(counts) < 2:
        return None, {**receipt, "status": "missing_two_camera_boundary"}

    def residual(x):
        p = rectangle(x, axes)
        uv = {k: project(cams[k]["P"], p)[0] for k in views}
        return np.array(
            [
                uv[k][j] @ line[:2] + line[2]
                for k, i, line in obs
                for j in (i, (i + 1) % 4)
            ]
        )

    widths = abs(base[1] - base[0])
    heights = abs(base[2] - base[3])
    radius = np.array(
        [min(0.6, 0.28 * widths)] * 2 + [min(0.6, 0.28 * heights)] * 2 + [0.6]
    )
    lo, hi = base - radius, base + radius

    def fixed(d):
        return least_squares(
            lambda x: residual(np.append(x, d)),
            base[:4],
            bounds=(lo[:4], hi[:4]),
            loss="huber",
            f_scale=2.5,
        )

    if lock_depth:
        opt = fixed(0)
        x = np.append(opt.x, 0.0)
    else:
        opt = least_squares(residual, base, bounds=(lo, hi), loss="huber", f_scale=2.5)
        x = opt.x
    err = abs(residual(x))
    med, p90 = np.quantile(err, [0.5, 0.9])
    receipt.update(
        median_residual_px=float(med),
        p90_residual_px=float(p90),
        fitted_depth_shift_m=float(x[-1]),
        source_edge_offsets_m=(x - base).tolist(),
    )
    if med > 2.5 or p90 > 5 or np.any(abs(x - base) > 0.98 * radius):
        return None, {**receipt, "status": "inconsistent_or_bound_limited"}
    if not lock_depth:
        rms = lambda v: float(np.sqrt(np.mean(np.minimum(abs(v), 10) ** 2)))
        change = [rms(fixed(x[-1] + d).fun) - rms(err) for d in (-0.15, 0.15)]
        receipt["plus_minus_depth_rms_change_px"] = change
        if min(change) < 0.5:
            return None, {**receipt, "status": "weak_depth_constraint"}
    return rectangle(x, axes), {**receipt, "status": "accepted"}


def run(group, mode, *, geometry_path=None, boxes_path=None):
    src = geometry_path or PREVIOUS / (group + "selective-geometry.json")
    old = json.loads(src.read_bytes())
    boxes_path = boxes_path or PREVIOUS / (group + "boxes.json" if group else "construction-boxes.json")
    boxes = json.loads(boxes_path.read_bytes())
    names = old["construction_views"]
    cams = cameras(names, {k: boxes[k]["size"] for k in names})
    segments = {}
    for k in names:
        path = DATA / "images/dslr_images_undistorted" / k
        if hashlib.sha256(path.read_bytes()).hexdigest() != boxes[k]["sha256"]:
            raise ValueError("Source image mismatch")
        segments[k] = detect_segments(path, boxes[k]["size"])
    out = {
        "construction_views": names,
        "parent_geometry_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "mode": mode,
        "openings": [],
        "trials": [],
    }
    for original in old["openings"]:
        prior = np.array(original["corners_m"])
        n = np.array(original["plane_normal"])
        axes = frame_prior(prior, n)
        views = {}
        for k in [names[0], *original["peer_box_indices"]]:
            uv, depth = project(cams[k]["P"], prior)
            if depth.min() > 0:
                views[k] = observe(uv, segments[k], boxes[k]["size"])
        proposal, evidence = solve(axes, views, cams, mode == "locked")
        entry = copy.deepcopy(original)
        if proposal is not None:
            motion = np.linalg.norm(proposal - prior, axis=1)
            evidence["max_corner_movement_m"] = float(motion.max())
            if motion.max() >= 0.01:
                entry.update(
                    corners_m=proposal.tolist(),
                    width_m=float(np.linalg.norm(proposal[1] - proposal[0])),
                    height_m=float(np.linalg.norm(proposal[3] - proposal[0])),
                    plane_normal=axes[3].tolist(),
                )
            else:
                evidence["status"] = "below_minimum_motion"
        out["openings"].append(entry)
        out["trials"].append(
            {"source_index": original["source_index"], "views": views, **evidence}
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=["first", "opposite"], required=True)
    p.add_argument("--mode", choices=["locked", "free"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mesh", type=Path, required=True)
    a = p.parse_args()
    out = run("" if a.group == "first" else "opposite-", a.mode)
    write_mesh(out, a.mesh)
    a.output.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
