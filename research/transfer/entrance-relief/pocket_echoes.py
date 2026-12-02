"""Check the assumed pocket depth with raw returns around every exported entrance."""

import json
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Point
from worldblox.grid import Grid

sys.path.append(str(Path(__file__).resolve().parents[1] / "return-roofs"))
from returns_fit import extract


def relative_profiles(along, side, above, width, height):
    """Use equal-height exterior strips to distinguish local relief from a shifted wall."""
    rows = []
    half = width / 2
    strips = (
        (-half - 1, -half - 0.15),
        (-half + 0.08, half - 0.08),
        (half + 0.15, half + 1),
    )
    for low, high in zip((0.15, 0.7, 1.25), (0.7, 1.25, min(1.9, height - 0.05))):
        mask = (above >= low) & (above < high) & (abs(side) < 1)
        groups = [
            side[mask & (along >= left) & (along < right)] for left, right in strips
        ]
        row = {"heights_m": [low, high], "counts": [len(g) for g in groups]}
        if all(len(g) >= 3 for g in groups):
            left, center, right = [float(np.median(g)) for g in groups]
            row["median_offsets_m"] = [left, center, right]
            row["flank_difference_m"] = abs(left - right)
            row["relative_recess_m"] = (left + right) / 2 - center
            row["within_strip_iqr_m"] = [
                float(np.percentile(g, 75) - np.percentile(g, 25)) for g in groups
            ]
        rows.append(row)
    return rows


def check(package, *, with_flanks=False):
    manifest = json.loads((package / "manifest.json").read_bytes())
    records = [
        r
        for f in manifest["features"]
        for p in f["pieces"]
        for r in p.get("mapped_access_points", [])
    ]
    region = shapely.union_all([Point(r["east_south_m"]).buffer(3) for r in records])
    out = {}
    for flight in ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"):
        samples = extract(Grid(manifest["bounds_wsen"]), region, flight, classes=(1, 6))
        samples = samples[(samples[:, 3] == 1) & (samples[:, 4] == 1), :3]
        rows = []
        for r in records:
            normal = np.array(r["normal_east_south"])
            difference = samples[:, :2] - r["east_south_m"]
            side = difference @ normal
            along = difference @ np.array([-normal[1], normal[0]])
            above = samples[:, 2] - r["threshold_elevation_m"]
            mask = (
                (abs(along) < r["width_m"] / 2)
                & (abs(side) < 1)
                & (above > 0.05)
                & (above < r["height_m"] - 0.05)
            )
            row = dict(node=r["osm_node"], wall_offsets_m=side[mask].tolist())
            if with_flanks:
                row["profiles"] = relative_profiles(
                    along, side, above, r["width_m"], r["height_m"]
                )
            rows.append(row)
        out[flight] = rows
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            check(Path(sys.argv[1]), with_flanks="--flanks" in sys.argv[2:]), indent=2
        )
    )
