"""Summarize candidate bands without assuming they are deck returns."""
from collections import Counter
import json

from inspect_bridge import FLIGHTS, HERE
import numpy as np

report = json.loads((HERE / "geometry-readback.json").read_text())
length = report["length"]
results = {}
for flight in FLIGHTS:
    s, t, h, classification = np.load(HERE / f"hilgard-{flight}-all-classes.npz")["points"].T
    inside = (s >= 0) & (s <= length) & (abs(t) <= 1.5)
    upper = inside & (h >= 66.55) & (h <= 67.05)
    regions = {
        "span_lower_center": inside & (abs(t) <= 1) & (h >= 65) & (h < 66.35),
        "span_upper_negative_flank": upper & (t < -.5),
        "span_upper_center": upper & (abs(t) <= .5),
        "span_upper_positive_flank": upper & (t > .5),
        "start_bank": (s >= -2) & (s < 0) & (abs(t) <= 1) & (h >= 65) & (h < 69),
        "end_bank": (s > length) & (s <= length + 2) & (abs(t) <= 1) & (h >= 65) & (h < 69),
    }
    results[flight] = {}
    for region, mask in regions.items():
        results[flight][region] = dict(
            returns=int(mask.sum()),
            classes=dict(Counter(map(int, classification[mask]))),
            station_bins=sorted(set(np.floor(s[mask]).astype(int).tolist())),
            median_elevation_m=round(float(np.median(h[mask])), 3) if mask.any() else None,
        )
(HERE / "survey-summary.json").write_text(json.dumps(results, indent=2) + "\n")
