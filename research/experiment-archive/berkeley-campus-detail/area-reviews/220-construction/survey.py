from probe import OUT, a, b, axis, north, grid

import numpy as np
from shapely import Polygon

from returns_fit import extract

region = Polygon([a - 4*axis - 3*north, b + 4*axis - 3*north,
                  b + 4*axis + 6*north, a - 4*axis + 6*north])
for source in ('CA_AlamedaCo_3_2021', 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'):
    points = extract(grid, region, source, classes=tuple(range(32)), point_source_ids=True)
    delta = points[:, :2] - a
    local = np.column_stack((delta @ axis, delta @ north, points[:, 2:]))
    np.save(OUT / f'{source}.npy', local)
    print(source, local.shape)
    for level in np.arange(97, 108, .25):
        p = local[(local[:,2] >= level) & (local[:,2] < level+.25) & (local[:,1] > -.75) & (local[:,1] < 2.5)]
        if len(p):
            print(level, len(p), np.round(np.quantile(p[:,:2],[.05,.5,.95],axis=0),2).tolist())
