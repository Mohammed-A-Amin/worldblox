"""Screen other campus wall frames for repeatable projecting surfaces in two flights."""
import json
from pathlib import Path

import numpy as np

from shelves import fit


def corroboration(data, feature):
    station, depth, height, cls, first, last = data.T
    usable = (cls == 6) | ((cls == 1) & (first == 1) & (last == 1))
    # Only outward returns discriminate a projection from the flat wall.
    inside = usable & (station >= feature["start_m"]) & (station <= feature["end_m"])
    inside &= (depth >= .15) & (depth <= feature["outward_m"] + .10)
    near = inside & (abs(height - feature["height_m"]) <= .10)
    below = inside & (abs(height - feature["height_m"] + .4) <= .10)
    above = inside & (abs(height - feature["height_m"] - .4) <= .10)
    bins = np.floor((station[near] - feature["start_m"]) / .5)
    return dict(on=int(near.sum()), below=int(below.sum()), above=int(above.sum()),
                occupied_half_metre_bins=len(np.unique(bins)))


def main():
    root = Path("build/wall-observability")
    edges = json.loads((root / "edges.json").read_bytes())["features"]
    original = {"w473598462-e0010", "w185769363-e0006"}
    rows = []
    eligible = 0
    with np.load(root / "primary_lidar.npz") as primary, np.load(root / "evaluation_only_lidar.npz") as older:
        for key, edge in edges.items():
            if key in original or edge["ring"] != "exterior" or len(edge["members"]) != 1:
                continue
            data = primary[key]
            if len(data) < 25:
                continue
            eligible += 1
            for feature in fit(data, edge, np.quantile(data[:, 2], .95)):
                rows.append(dict(edge=key, host=edge["members"][0], **feature,
                                 older=corroboration(older[key], feature)))
    print(json.dumps(dict(eligible_edges=eligible, proposals=rows), indent=2))


if __name__ == "__main__":
    main()
