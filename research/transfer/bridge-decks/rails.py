"""Trace near-horizontal raised edges across adjacent bridge stations in the construction flight."""

import numpy as np
from shapely.geometry import Polygon


def trace(f, frame, record, points):
    center, axis, cross = map(
        np.array, (frame["center"], frame["axis"], frame["across"])
    )
    plane = np.asarray(f.deck_plane)
    xy = center + points[:, 0, None] * axis + points[:, 1, None] * cross
    h = points[:, 2] - xy @ plane[:2] - plane[2]
    half = frame["length_m"] / 2
    candidates = []
    for sign, edge in zip((-1, 1), record["lateral_limits_m"]):
        band = (
            (abs(points[:, 0]) < half)
            & (abs(points[:, 1] - edge) < 1.15)
            & (h > 0.8)
            & (h < 1.45)
        )
        t, w = points[band, :2].T
        z = h[band]
        if len(t) < 15:
            continue
        stations = np.floor(t + half).astype(int)
        # Rank by distinct longitudinal metres first, then by return count.
        best = None
        for mid in np.arange(edge - 1, edge + 1, 0.1):
            for ht in np.arange(0.87, 1.43, 0.07):
                hit = (abs(w - mid) < 0.15) & (abs(z - ht) < 0.105)
                covered = np.unique(stations[hit])
                score = (len(covered), int(hit.sum()))
                if best is None or score > best[0]:
                    best = (score, hit)
        hit = best[1]
        used = np.unique(stations[hit])
        for run in np.split(used, np.flatnonzero(np.diff(used) > 2) + 1):
            if len(run) < max(4, 0.45 * frame["length_m"]):
                continue
            valid = hit & np.isin(stations, run)
            start, end = np.quantile(t[valid], [0.015, 0.985])
            if end - start < 3:
                continue
            w0 = float(np.median(w[valid]))
            height = float(np.median(z[valid]))
            pts = center + np.array([start, end])[:, None] * axis + w0 * cross
            # Width determined by observed top returns; tubing and post dimensions remain estimates.
            radius = float(np.clip(np.quantile(abs(w[valid] - w0), 0.8), 0.045, 0.115))
            base = pts @ plane[:2] + plane[2]
            top = np.c_[pts[:, 0], base + height, pts[:, 1]]
            candidates.append(
                dict(
                    top_xyz=top.tolist(),
                    height_m=height,
                    radius_m=radius,
                    station_m=[float(start), float(end)],
                    lateral_m=w0,
                    side=int(sign),
                    occupied_stations=len(run),
                    construction_returns=int(valid.sum()),
                )
            )
            if sign * (w0 - edge) > -0.1:
                # Extend the edge strip to the measured rail so each upright meets the deck.
                outer = pts + cross * sign * (radius + 0.04)
                inner = pts + cross * (edge - w0 - sign * 0.22)
                f.geometry = f.geometry.union(
                    Polygon([inner[0], inner[1], outer[1], outer[0]])
                )
    return candidates
