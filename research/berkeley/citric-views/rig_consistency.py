"""Test whether measured distances within the same rigid tripod stay constant in SfM units."""

import json
from itertools import combinations

import numpy as np
import pycolmap as pc
from prepare import BUILD, HERE, write


def main():
    source = BUILD / "rig"
    split = json.loads((HERE / "rig-split.json").read_bytes())
    lookup = {
        r["sha1"] + ".jpg": (r["vantage"], r["sensor"]) for r in split["construction"]
    }
    result = {}
    for item in json.loads((source / "result.json").read_bytes())["components"]:
        rec = pc.Reconstruction(source / item["reconstruction_directory"])
        centers = {
            lookup[rec.image(i).name]: rec.image(i).projection_center()
            for i in rec.reg_image_ids()
        }
        pairs = {}
        for a, b in combinations(range(5), 2):
            ds = {
                v: float(np.linalg.norm(centers[v, a] - centers[v, b]))
                for v in range(16)
                if (v, a) in centers and (v, b) in centers
            }
            if not ds:
                continue
            vals = np.array(list(ds.values()))
            lo, med, hi = np.quantile(vals, [0.1, 0.5, 0.9])
            pairs[f"{a}-{b}"] = {
                "source_vantage_count": len(vals),
                "distances_arbitrary_model_units": ds,
                "p10_median_p90_arbitrary_units": [float(lo), float(med), float(hi)],
                "p90_p10_ratio": float(hi / lo) if lo > 1e-10 else None,
            }
        spread = [
            v["p90_p10_ratio"]
            for v in pairs.values()
            if v["source_vantage_count"] >= 3 and v["p90_p10_ratio"] is not None
        ]
        result[str(item["component"])] = {
            "ratios_by_sensor_pair": pairs,
            "median_repeated_pair_p90_p10": float(np.median(spread)),
            "range_of_ratios": [min(spread), max(spread)],
            "pairs_with_at_least_3_vantages": len(spread),
        }
        print(
            item["component"], len(spread), np.median(spread), min(spread), max(spread)
        )
    write(HERE / "rig-consistency.json", result)


if __name__ == "__main__":
    main()
