"""Qualify measured widths using construction-flight ground and first returns, never eval data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from paths import ALONG, HERE, OUT, REGIONS, Grid
from worldblox.survey import _cached_scan, PRIMARY, HALO


def build(region):
    grid = Grid(REGIONS[region])
    cache = (
        Path(".cache/worldblox/survey") if region == "campus" else OUT / "source-survey"
    )
    ground, surface, source = _cached_scan(grid, cache, PRIMARY)
    valid = np.isfinite(ground)
    if valid.any():
        dist, nearest = distance_transform_edt(~valid, return_indices=True)
        hag = surface - ground[tuple(nearest)]
        hag[dist > 3.5] = np.nan
    else:
        hag = np.full_like(surface, np.nan)
    d = json.loads((HERE / (region + "-predictions.json")).read_bytes())
    records = {}
    for t in d["stations"]:
        row = {}
        for arm in ("agreement", "relative"):
            edges = t[arm]["edges"]
            if edges is None:
                row[arm] = {"status": "no_optical_proposal", "edges": None}
                continue
            p = np.array(t["p"])
            a = np.array(t["along"])
            n = np.array([-a[1], a[0]])
            offsets = np.array([edges[0], 0, edges[1]])
            xy = p + ALONG[:, None, None] * a + offsets[None, :, None] * n
            ix = np.floor(xy + HALO).astype(int)
            h = hag[ix[:, :, 1], ix[:, :, 0]]
            good = np.isfinite(h)
            low = good & (h < 1.5)
            yes = (
                good.sum() >= 10
                and low.sum() >= 0.7 * good.sum()
                and low[:, 1].sum() >= 5
            )
            centered = list(np.array([-1, 1]) * (edges[1] - edges[0]) / 2)
            row[arm] = {
                "status": "accepted" if yes else "missing_or_elevated_surface",
                "edges": centered if yes else None,
                "finite_height_samples": int(good.sum()),
                "low_height_samples": int(low.sum()),
                "low_center_stations": int(low[:, 1].sum()),
            }
        records[t["id"]] = row
    source = dict(source)
    node_hashes = source.pop("raw_sha256")
    source["raw_node_manifest_sha256"] = hashlib.sha256(
        json.dumps(node_hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (HERE / (region + "-laser.json")).write_text(
        json.dumps(
            {"source": source, "cases": records}, sort_keys=True, separators=(",", ":")
        )
        + "\n"
    )
    print(
        region,
        [
            (k, sum(bool(r[k]["edges"]) for r in records.values()))
            for k in ("relative", "agreement")
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("region", choices=list(REGIONS))
    build(p.parse_args().region)
