"""Read both pinned EPT surveys over the Haas southern steps."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import laspy
import numpy as np

from probe import OUT, V21, read
from worldblox.grid import Grid
from worldblox.survey import GEODETIC_RADIUS, _intersects, _mercator

grid = Grid(read(V21 / "Rebuilt/geometry/manifest.json")["bounds_wsen"])
x, y = _mercator(*grid.lonlat(np.array([1071, 1101]), np.array([521, 554])))
bbox = (x.min(), y.min(), x.max(), y.max())


def extract(path):
    las = laspy.read(path)
    x, y = np.asarray(las.x), np.asarray(las.y)
    inside = (x >= bbox[0]) & (x <= bbox[2]) & (y >= bbox[1]) & (y <= bbox[3])
    inside &= ~np.asarray(las.withheld, dtype=bool)
    lon = np.degrees(x[inside] / GEODETIC_RADIUS)
    lat = np.degrees(np.arctan(np.sinh(y[inside] / GEODETIC_RADIUS)))
    return np.c_[np.transpose(grid.project(lon, lat)), np.asarray(las.z)[inside],
                 np.asarray(las.classification)[inside]]


for dataset in ("CA_AlamedaCo_3_2021", "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018"):
    cache = Path(".cache/worldblox/survey/raw") / dataset
    cube = json.loads((cache / "ept.json").read_bytes())["bounds"]
    paths = sorted(path for path in (cache / "ept-data").glob("*.laz")
                   if _intersects(path.stem, bbox, cube))
    with ThreadPoolExecutor(max_workers=5) as executor:
        points = np.concatenate(list(executor.map(extract, paths)))
    np.savez_compressed(OUT / f"{dataset}.npz", points=points, tiles=[p.name for p in paths])
    print(dataset, len(points), np.unique(points[:, 3], return_counts=True))
