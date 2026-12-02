"""Cross-flight test of repeated upper-wall depth profiles from path-aligned lidar strips."""
import argparse
import json
from pathlib import Path

import numpy as np


def samples(path, low, high):
    with np.load(path) as data:
        use = (data["z"] >= low) & (data["z"] < high)
        return (data["st"][use] // 2).astype(int), data["z"][use], data["side"][use], data["src"][use]


def fit(train, test):
    station, height, depth, _ = train
    target, elevation, reference, _ = test
    # Balance facade stations by modeling depth relative to each station's median.
    centers = {s: np.median(depth[station == s]) for s in np.unique(station)
               if np.count_nonzero(station == s) >= 20}
    use = np.isin(station, list(centers))
    keep = np.isin(target, list(centers))
    if not use.any() or not keep.any():
        return {"samples": 0}
    offsets = depth[use] - np.array([centers[s] for s in station[use]])
    best = None
    for period in np.arange(2.8, 5.11, .05):
        phase = ((height[use] % period) / period * 12).astype(int)
        if np.bincount(phase, minlength=12).min() < 10:
            continue
        profile = np.array([np.median(offsets[phase == i]) for i in range(12)])
        loss = np.mean(abs(offsets - profile[phase]))
        if best is None or loss < best[0]:
            best = loss, period, profile
    if best is None:
        return {"samples": 0}
    _, period, profile = best
    delta = reference[keep] - np.array([centers[s] for s in target[keep]])
    correction = profile[((elevation[keep] % period) / period * 12).astype(int)]
    return dict(samples=int(keep.sum()), period_m=round(period, 2),
                flat_mae_m=round(np.mean(abs(delta)), 4),
                periodic_mae_m=round(np.mean(abs(delta-correction)), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", help="File prefix before -{flight}-{wall}.npz")
    parser.add_argument("low", type=float)
    parser.add_argument("high", type=float)
    args = parser.parse_args()
    rows = []
    for wall in range(4):
        raw, older = [samples(Path(f"{args.prefix}-{flight}-{wall}.npz"), args.low, args.high)
                      for flight in range(2)]
        for held in [*np.unique(raw[3]), None]:
            keep = raw[3] != held if held is not None else np.ones(len(raw[3]), bool)
            train = tuple(col[keep] for col in raw)
            test = tuple(col[~keep] for col in raw) if held is not None else older
            rows.append(dict(wall=wall, holdout=int(held) if held is not None else "older",
                             **fit(train, test)))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
