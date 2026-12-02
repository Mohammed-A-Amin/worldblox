"""Extract longitudinal and lateral ground profiles around the registered entrance."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon
from worldblox.grid import Grid

sys.path.append(str(Path(__file__).resolve().parents[1]/"return-roofs"))
from returns_fit import extract


def profiles(grid, strip, center, dataset):
    def xy(st, side):
        return strip["a"]+st*strip["d"]+side*strip["v"]
    polygon = Polygon([xy(center+x,y) for x,y in [(-13,2),(13,2),(13,17),(-13,17)]])
    points = extract(grid,polygon,dataset,classes=(0,1,2,6,8))
    offset = points[:,:2]-strip["a"]
    station, normal = offset@strip["d"]-center, offset@strip["v"]
    elevation = points[:,2]
    rows = []
    for x in np.arange(-8.,8.01,.25):
        for y in np.arange(3.,16.,.15):
            mask = (abs(station-x)<.375)&(abs(normal-y)<.075)&(elevation>68)&(elevation<76)
            if mask.any():
                rows.append([x,round(y,2),round(float(np.median(elevation[mask])),3),int(mask.sum())])
    return rows


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","strip","measurements","output"):
        p.add_argument(name,type=Path)
    p.add_argument("datasets",nargs=2)
    a=p.parse_args()
    grid=Grid(json.loads((a.base/"manifest.json").read_bytes())["bounds_wsen"])
    center=json.loads(a.measurements.read_bytes())["canopy_center_station_m"]
    rows={ds:profiles(grid,np.load(a.strip),center,ds) for ds in a.datasets}
    a.output.write_text(json.dumps(rows)+"\n")
