"""Re-crop both local flights, retaining LAS classes around the crossing."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import laspy
import numpy as np
from shapely import points, line_locate_point, distance

from audit import GRID, HERE, PROFILE, path
from worldblox.survey import GEODETIC_RADIUS, _intersects, _mercator


def read_tile(filename, bbox):
    las = laspy.read(filename)
    x, y = np.asarray(las.x), np.asarray(las.y)
    x0, y0, x1, y1 = bbox
    keep = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & ~np.asarray(las.withheld, dtype=bool)
    lon = np.degrees(x[keep] / GEODETIC_RADIUS)
    lat = np.degrees(np.arctan(np.sinh(y[keep] / GEODETIC_RADIUS)))
    east, south = GRID.project(lon, lat)
    return np.column_stack((east, south, np.asarray(las.z)[keep], np.asarray(las.classification)[keep]))


def main():
    line, start, end, _ = path()
    x0, y0, x1, y1 = line.buffer(5).bounds
    x, y = _mercator(*GRID.lonlat(np.array([x0,x1]), np.array([y0,y1])))
    bbox = (min(x), min(y), max(x), max(y))
    result = {}
    for dataset, _, _ in PROFILE["flight_counts"]:
        cache = Path(".cache/worldblox/survey/raw") / dataset
        cube = json.loads((cache / "ept.json").read_bytes())["bounds"]
        files = sorted(p for p in (cache / "ept-data").glob("*.laz") if _intersects(p.stem, bbox, cube))
        with ThreadPoolExecutor(max_workers=4) as pool:
            cloud = np.concatenate(list(pool.map(lambda file: read_tile(file, bbox), files)))
        xy = points(cloud[:, :2])
        station = line_locate_point(line, xy) - start
        lateral = distance(line, xy)
        corridor = cloud[lateral <= 1.0]
        profile = []
        for i in range(-2, 25):
            local = (abs(station-i) < .5) & (lateral <= 1.)
            bands = {}
            for kind in np.unique(cloud[local, 3]):
                z = np.sort(cloud[local & (cloud[:, 3] == kind), 2])
                groups = np.split(z, np.flatnonzero(np.diff(z) > .16) + 1)
                bands[str(int(kind))] = [[len(group), *np.round(np.quantile(group, [0,.5,1]), 3).tolist()]
                                         for group in groups]
            profile.append(dict(station_m=i, classes=bands))
        result[dataset] = dict(ept_nodes=[p.stem for p in files], bbox_web_mercator=list(bbox),
                               total_points=len(cloud), corridor_points=len(corridor), profile=profile)
        np.savez_compressed(HERE / f"{dataset}-classified.npz", cloud=cloud, station_m=station, distance_m=lateral)
    (HERE / "classified.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
