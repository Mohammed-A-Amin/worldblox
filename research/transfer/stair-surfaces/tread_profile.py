"""Fit tread elevations using construction-flight medians and report separate flight errors."""
import json
import sys
from pathlib import Path
import numpy as np


def fit(row):
    samples = np.asarray(row["primary"])
    n = row["count"]
    if not len(samples):
        return None
    t = samples[:,0].astype(int)
    levels = np.full(n, np.nan)
    for i in range(n):
        group = samples[t == i,1]
        if len(group) >= 2 and np.ptp(group) < 0.45:
            levels[i] = np.median(group)
    supported = np.flatnonzero(np.isfinite(levels))
    if len(supported)<max(4,0.4*n):
        return None
    # Preserve the old ends through unsupported leading/trailing treads.
    index = np.arange(n)
    return np.interp(index, supported, levels[supported], left=np.nan, right=np.nan)


def report(rows):
    output = []
    for row in rows:
        prof = fit(row)
        if prof is None:
            continue
        r = dict(feature=row["feature"], count=row["count"], supported_span=int(np.isfinite(prof).sum()))
        for key in ("primary","older"):
            pts = np.array(row[key])
            if not len(pts):
                continue
            pred = prof[pts[:,0].astype(int)]
            good = np.isfinite(pred)
            if good.any():
                r[key] = dict(points=int(good.sum()), baseline_mae_m=float(abs(pts[good,1]-pts[good,2]).mean()),
                              candidate_mae_m=float(abs(pts[good,1]-pred[good]).mean()))
        output.append(r)
    return output


if __name__ == "__main__":
    print(json.dumps(report(json.loads(Path(sys.argv[1]).read_bytes())),indent=2))
