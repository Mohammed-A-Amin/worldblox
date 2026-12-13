"""Extract raw returns in the central entrance's station/outward/elevation frame."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from returns_fit import extract
from worldblox.grid import Grid

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parents[1] / "ground-photo-campus"
EDGE = json.loads(Path("build/wall-observability/edges.json").read_text())["features"]["r21101411-e0003"]
DATASETS = ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018")


def main():
    manifest = json.loads((NATIVE / "Rebuilt/geometry/manifest.json").read_text())
    grid = Grid(manifest["bounds_wsen"])
    x0 = np.asarray(EDGE["start"])
    axis = np.asarray(EDGE["axis"])
    out = np.asarray(EDGE["outward"])
    region = Polygon([x0 + s*axis + d*out for s,d in [(24,-5),(45,-5),(45,16),(24,16)]])
    for dataset in DATASETS:
        points = extract(grid, region, dataset, classes=(0,1,2,6,8), point_source_ids=True)
        delta = points[:, :2] - x0
        np.save(HERE / (dataset + ".npy"), np.column_stack((delta @ axis, delta @ out, points[:,2:])))
        print(dataset, len(points))


if __name__ == "__main__":
    main()
