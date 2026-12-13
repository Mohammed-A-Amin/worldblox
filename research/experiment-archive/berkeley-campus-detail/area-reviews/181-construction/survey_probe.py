"""Count ground-class returns within the mapped stair footprint and its surroundings."""
from pathlib import Path
import numpy as np
from shapely.geometry import LineString
from returns_fit import extract
from worldblox.grid import Grid
from benchmark_native import read

from probe import DEST, BASE, FLIGHTS

line = LineString([(1307.275346913539,474.11108943401393),
                   (1309.0966406165135,484.97740704038597),
                   (1311.6218159413133,494.8336787814332)])
grid = Grid(read(BASE/'Rebuilt/geometry/manifest.json')['bounds_wsen'])
for year, flight in zip((2021, 2018), FLIGHTS):
    for label, poly in [('core', line.buffer(.594999,cap_style='flat')),
                        ('footprint',line.buffer(.85,cap_style='flat')),
                        ('nearby',line.buffer(10))]:
        pts = extract(grid, poly, flight, classes=(2,))
        print(year, label, len(pts), flush=True)
        if label == 'core':
            np.save(DEST/f'{year}-survey-core.npy',pts)
