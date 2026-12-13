"""Evaluate a P441-style fit on the matched native survey sample coordinates."""
import numpy as np
import shapely

from survey_frame import DEST, line
from tread_profile import fit

points = np.load(DEST/'2021-core.npy')
count = 58
stations = shapely.line_locate_point(line, shapely.points(points[:,:2]), normalized=True)*count
sample = np.column_stack((stations, points[:,2]))
levels = fit({'primary': sample, 'count': count})
prediction = levels[stations.astype(int)]
inside = np.isfinite(prediction)
error = abs(prediction[inside]-points[inside,2])
print('supported span', np.flatnonzero(np.isfinite(levels))[[0,-1]].tolist())
print('in-flight fit:', int(inside.sum()), 'MAE', error.mean(), 'P90', np.quantile(error,.9))
print('fit levels:', np.round(levels,3).tolist())
