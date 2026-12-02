"""Measure repeatable upright wall support from raw airborne returns in the window-height band."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from extract import HERE, OUT, G01
from worldblox.grid import Grid
from worldblox.survey import HALO, _fingerprint

sys.path.append(str(G01))
from points import digest

LABELS = ("primary_lidar", "evaluation_only_lidar")


class LocalGround:
    def __init__(self, grid, dataset):
        p = Path(".cache/worldblox/survey/derived") / _fingerprint(grid) / dataset
        stats = json.loads((p / "source.json").read_bytes())
        raster = p / "raster.npz"
        if digest(raster) != stats["raster_sha256"]:
            raise ValueError("Changed ground raster")
        with np.load(raster) as arrays:
            g = arrays["ground"]
        dist, ix = distance_transform_edt(~np.isfinite(g), return_indices=True)
        self.nearest = g[tuple(ix)]
        self.nearest[dist > 3.5] = np.nan

    def __call__(self, xz):
        ix = np.floor(xz + HALO).astype(int)
        return self.nearest[ix[..., 1], ix[..., 0]]


def samples(points, edge, ground):
    if len(points) == 0:
        return np.empty((0, 4)), {
            "raw_points": 0,
            "stations": 0,
            "source_status": "outside_or_no_eligible_raw",
        }
    a, n, z, cls, first, order = points.T
    station = np.floor((a - 2) / 2).astype(int)
    count = int(station.max()) + 1
    centers = 2 + (np.arange(count) + 0.5) * 2
    start = np.asarray(edge["start"])
    axis = np.asarray(edge["axis"])
    out = np.asarray(edge["outward"])
    pos = start + centers[:, None] * axis
    base_sample = ground(
        pos[:, None, :] + np.array([0.75, 1.5, 2.25])[None, :, None] * out
    )
    floor = np.full(count, np.nan)
    tops = floor.copy()
    for i, values in enumerate(base_sample):
        if np.isfinite(values).any():
            floor[i] = np.nanmedian(values)
    # Use each flight's upper first-return band inside the parent, not the other flight's roof.
    interior = (n < -1.5) & (first == 1)
    for k in np.unique(station[interior]):
        zs = z[interior & (station == k)]
        if len(zs) >= 2:
            tops[k] = np.quantile(zs, 0.75)
    h = z - floor[station]
    eligible = (first == 1) & ((cls == 6) | ((cls == 1) & (order == 1)))
    mid = eligible & (h >= 1.5) & (h <= 8.5) & (z <= tops[station] - 1)
    diagnostics = {
        "raw_points": len(points),
        "stations": count,
        "direct_or_near_ground_stations": int(np.isfinite(floor).sum()),
        "interior_top_stations": int(np.isfinite(tops).sum()),
        "usable_ground_top_stations": int(np.sum((tops - floor) >= 2.5)),
        "eligible_nonvegetation_proxy_first_only_returns": int(eligible.sum()),
        "window_band_returns": int(mid.sum()),
        "source_status": "raw_available",
    }
    return np.column_stack([a[mid], n[mid], h[mid], z[mid]]), diagnostics


def voxels(xyz):
    idx = np.floor(xyz[:, :3] / 0.5).astype(int)
    cells, inv, n = np.unique(idx, axis=0, return_inverse=True, return_counts=True)
    pix = np.column_stack([np.bincount(inv, weights=v) / n for v in xyz.T])
    ah = np.unique(cells[:, [0, 2]], axis=0, return_inverse=True)[1]
    return pix, ah


def pick_cells(p, keys, slope, bias, mid):
    residual = np.abs(p[:, 1] - (bias + slope * (p[:, 0] - mid)))
    order = np.argsort(residual)
    order = order[residual[order] <= 0.22]
    _, first = np.unique(keys[order], return_index=True)
    ids = order[first]
    return ids, residual[ids]


def regression(v, mid):
    x = np.column_stack([v[:, 0] - mid, np.ones(len(v))])
    return np.linalg.lstsq(x, v[:, 1], rcond=None)[0]


def fit(points, edge, ground):
    raw, diag = samples(points, edge, ground)
    if not len(raw):
        return {**diag, "status": "no_window_band_returns"}
    p, key = voxels(raw)
    total = len(np.unique(key))
    diag.update(spatial_voxels=len(p), occupied_along_height_cells=total)
    if total < 12:
        return {**diag, "status": "few_observed_cells"}
    mid = edge["length_m"] / 2
    slopes = np.tan(np.deg2rad(np.arange(-6, 7, 2)))
    offsets = np.arange(-2.75, 2.751, 0.1)
    scores = []
    for m in slopes:
        ds = p[:, 1] - m * (p[:, 0] - mid)
        for b in offsets:
            valid = np.abs(ds - b) <= 0.22
            votes = len(np.unique(key[valid]))
            if votes >= 12:
                scores.append(
                    (
                        votes,
                        -np.median(np.abs(ds[valid] - b)),
                        -abs(b),
                        float(m),
                        float(b),
                    )
                )
    if not scores:
        return {**diag, "status": "no_dominant_plane"}
    best = max(scores)
    _, _, _, m, b = best
    ids, _ = pick_cells(p, key, m, b, mid)
    m, b = regression(p[ids], mid)
    ids, res = pick_cells(p, key, m, b, mid)
    if (
        len(ids) < 12
        or len(ids) < 0.40 * total
        or (abs(m) > np.tan(np.deg2rad(6)))
        or abs(b) > 2.75
    ):
        return {**diag, "status": "weak_or_oblique"}
    q = p[ids]
    if np.quantile(res, 0.90) > 0.20:
        return {**diag, "status": "thick_plane"}
    s = q[:, 0]
    h = q[:, 2]
    s0, s1 = np.quantile(s, [0, 1])
    h0, h1 = np.quantile(h, [0, 1])
    sb = np.floor(s / 2).astype(int)
    hb = np.floor(h).astype(int)
    if s1 - s0 < 6 or h1 - h0 < 2 or len(set(sb)) < 3 or len(set(hb)) < 3:
        return {**diag, "status": "insufficient_spread"}
    across_stations = sum(len(set(hb[sb == i])) >= 2 for i in set(sb))
    across_bands = sum(len(set(sb[hb == i])) >= 2 for i in set(hb))
    if min(across_stations, across_bands) < 2:
        return {**diag, "status": "single_strip_or_diagonal"}
    # Both half-support endpoints express displacement in a common local coordinate system.
    central = np.array([(3 * s0 + s1) / 4, (s0 + 3 * s1) / 4])
    for votes, _, _, other_m, other_b in scores:
        if (
            votes >= 0.85 * len(ids)
            and np.min(abs((other_b - b) + (other_m - m) * (central - mid))) >= 0.60
        ):
            return {**diag, "status": "competing_surface"}
    parity = (np.floor(s / 0.5).astype(int) + np.floor(h / 0.5).astype(int)) % 2
    if min(sum(parity == 0), sum(parity == 1)) < 4 or any(
        np.ptp(s[parity == i]) < 1e-6 for i in [0, 1]
    ):
        return {**diag, "status": "insufficient_fold_support"}
    fits = [regression(q[parity == i], mid) for i in [0, 1]]
    pred = [mm * (central - mid) + bb for mm, bb in fits]
    discrepancy = float(np.max(np.abs(pred[0] - pred[1])))
    if discrepancy > 0.35:
        return {**diag, "status": "inconsistent_horizons"}
    return {
        **diag,
        "status": "measured",
        "offset_m": float(b),
        "slope": float(m),
        "normal_angle_deg": float(np.rad2deg(np.arctan(m))),
        "mid_m": mid,
        "along_support_m": [s0, s1],
        "height_support_m": [h0, h1],
        "support_cells": len(ids),
        "normal_p90_m": float(np.quantile(res, 0.9)),
        "normal_med_m": float(np.median(res)),
        "checkerboard_difference_m": discrepancy,
        "occupied_1m_along_absolute_navd88": sorted(
            {(int(x), int(y)) for x, y in zip(np.floor(s), np.floor(q[:, 3]))}
        ),
        "occupied_1m_along_height": [
            list(v)
            for v in sorted(
                {(int(x), int(y)) for x, y in zip(np.floor(s), np.floor(h))}
            )
        ],
    }


def run():
    rec = json.loads((OUT / "edges.json").read_bytes())
    grid = Grid()
    for label in LABELS:
        src = rec["flights"][label]
        raw = OUT / (label + ".npz")
        if digest(raw) != src["cropped_sha256"]:
            raise ValueError("Changed raw crop")
        ground = LocalGround(grid, src["dataset"])
        with np.load(raw) as source:
            results = {k: fit(source[k], e, ground) for k, e in rec["features"].items()}
        receipt = {
            "source": src,
            "grid": grid.bounds,
            "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "results": results,
        }
        (HERE / (label + "-planes.json")).write_text(
            json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n"
        )
        print(
            label,
            len(results),
            sum(r["status"] == "measured" for r in results.values()),
            flush=True,
        )


if __name__ == "__main__":
    run()
