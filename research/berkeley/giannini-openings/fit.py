"""Fit an opening front plane around each source observation, then check and refine using other source cameras."""

import sys

import numpy as np
import trimesh
from scipy.optimize import least_squares, linear_sum_assignment

from views import TRAIN, OUT, read, write
from geometry import (
    bounds,
    corners,
    images,
    lift,
    model,
    project,
    similarity,
    triangulate,
)


def plane(im, xyz, uv, bb, rng):
    mid = (bb[:2] + bb[2:]) / 2
    span = bb[2:] - bb[:2]
    loc = abs((uv - mid) / span)
    subset = (loc <= 0.80).all(1) & ~(loc < 0.38).all(1)
    pts = xyz[subset]
    pixels = uv[subset]
    if len(pts) < 12:
        return None
    tolerance = 0.006 * np.median(np.linalg.norm(pts - im.projection_center(), axis=1))
    best = 0
    best_med = float("inf")
    for _ in range(400):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        magnitude = np.linalg.norm(n)
        if magnitude <= 1e-12:
            continue
        n /= magnitude
        distances = abs((pts - a) @ n)
        ok = distances < tolerance
        if ok.sum() < best or ok.sum() < 12:
            continue
        med = np.median(distances[ok])
        if (int(ok.sum()), -med) > (best, -best_med):
            keep = ok
            best = int(ok.sum())
            best_med = med
    if not best:
        return None
    ctr = np.median(pts[keep], axis=0)
    _, _, v = np.linalg.svd(pts[keep] - ctr, full_matrices=False)
    n = v[-1]
    keep = abs((pts - ctr) @ n) < tolerance
    if keep.sum() < 12 or np.any(np.ptp(pixels[keep], axis=0) < span * 0.35):
        return None
    q = lift(im, corners(bb), ctr, n)
    if q is None:
        return None
    return (
        ctr,
        n,
        q,
        {
            "annular_tracks": len(pts),
            "inliers": int(keep.sum()),
            "p90_residual_source_units": float(
                np.quantile(abs((pts[keep] - ctr) @ n), 0.9)
            ),
            "tolerance_source_units": float(tolerance),
        },
    )


def projected(im, q):
    uv, z = project(im, q)
    return bounds(uv) if (z > 0).all() and np.isfinite(uv).all() else None


def optimized(p, attached, cams):
    bb = np.array(p["source_box"], float)
    span = bb[2:] - bb[:2]
    delta = np.tile(span, 2)

    def residual(x):
        b = bb + x * delta
        q = lift(
            cams[230],
            corners(b),
            np.array(p["plane_center"]),
            np.array(p["plane_normal"]),
        )
        loss = [x]
        for i, det in attached:
            yy = np.array(det["box"])
            scale = np.tile(np.maximum(12, yy[2:] - yy[:2]), 2)
            est = projected(cams[i], q)
            loss.append((est - yy) / scale if est is not None else np.ones(4) * 10)
        return np.concatenate(loss)

    fit = least_squares(
        residual, np.zeros(4), bounds=(-0.18, 0.18), loss="soft_l1", f_scale=0.05
    )
    return lift(
        cams[230],
        corners(bb + fit.x * delta),
        np.array(p["plane_center"]),
        np.array(p["plane_normal"]),
    )


def export(items, arm, tag):
    scene = trimesh.Scene()
    for it in items:
        q = it.get(arm)
        if q is None:
            continue
        mesh = trimesh.Trimesh(
            vertices=np.array(q), faces=[[0, 1, 2], [0, 2, 3]], process=False
        )
        mesh.visual.face_colors = (
            [80, 154, 211, 255] if it["kind"] == "window" else [141, 100, 62, 255]
        )
        scene.add_geometry(mesh, node_name=it["id"], geom_name=it["id"])
    if scene.geometry:
        scene.export(OUT / ("giannini-" + tag + arm + ".glb"))
    return len(scene.geometry)


def main():
    proposals = {
        int(k): v["boxes"] for k, v in read("construction-proposals.json").items()
    }
    tag = "context-" if "--context" in sys.argv else ""
    if "--augmented" in sys.argv or "--union" in sys.argv or "--paired" in sys.argv:
        proposals.update(
            {int(k): v["boxes"] for k, v in read("supplement-proposals.json").items()}
        )
        tag = "augmented-"
        if "--union" in sys.argv:
            tag = "union-"
        if "--paired" in sys.argv:
            tag = "paired-"
    m = model()
    cams = images(m, list(proposals))
    activity = {}
    if tag:
        from context_tracks import measured

        more = (
            [cams[r["i"]] for r in read("supplement.json")] if tag == "union-" else []
        )
        exclude = (
            [read("union-camera.json")["index"]] if tag in ("union-", "paired-") else []
        )
        if "--selection" in sys.argv:
            exclude.append(read("selection-camera.json")["index"])
            tag = "selection-" + tag
        xyz, ids, activity = measured(m, cams[230], more, exclude)
    else:
        xyz, ids = triangulate(m, TRAIN)
    uv, z = project(cams[230], xyz)
    rows = []
    rng = np.random.default_rng(3129)
    for k, det in enumerate(proposals[230]):
        bb = np.array(det["box"])
        p = {
            "id": f"{det['kind']}-{k}",
            "kind": det["kind"],
            "source_box": det["box"],
            "source_score": det["score"],
            "matches": {},
        }
        rows.append(p)
        f = plane(cams[230], xyz[z > 0], uv[z > 0], bb, rng)
        if f is None:
            continue
        ctr, n, q, e = f
        p.update(
            plane_center=ctr.tolist(),
            plane_normal=n.tolist(),
            single=q.tolist(),
            support=e,
        )
    for i in [n for n in cams if n != 230]:
        ds = proposals[i]
        sims = np.zeros((len(rows), len(ds)))
        for a, r in enumerate(rows):
            if "single" not in r:
                continue
            pred = projected(cams[i], np.array(r["single"]))
            if pred is None:
                continue
            for j, d in enumerate(ds):
                if d["kind"] == r["kind"]:
                    sims[a, j] = similarity(pred, np.array(d["box"]))
        a, b = linear_sum_assignment(-sims)
        for j, k in zip(a, b):
            if sims[j, k] >= 0.40:
                rows[j]["matches"][i] = {
                    "box": ds[k]["box"],
                    "score": ds[k]["score"],
                    "single_iou": float(sims[j, k]),
                }
    for r in rows:
        if len(r["matches"]) >= 2:
            r["multi"] = optimized(r, list(r["matches"].items()), cams).tolist()
    write(
        tag + "geometry.json",
        {
            "supporting_camera_observations": activity,
            "source_tracks": len(ids),
            "construction": list(cams),
            "frame": "published native COLMAP source units; no assumed meter scale",
            "rows": rows,
            "glb_candidate_counts": {
                key: export(rows, key, tag) for key in ("single", "multi")
            },
        },
    )
    print(
        len(ids),
        [
            (r["id"], r.get("support", {}).get("inliers"), list(r["matches"]))
            for r in rows
        ],
        flush=True,
    )


if __name__ == "__main__":
    main()
