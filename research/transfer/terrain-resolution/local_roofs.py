"""Test a photo-free elevation correction where neighboring surface returns agree."""
import numpy as np
import shapely

from worldblox.buildings import _lattice
from worldblox.experiment import mesh_heights
from worldblox.roof_fit import fit_mesh


def fit_local(mesh, polygon, survey):
    xy = _lattice(polygon, max(1, np.sqrt(polygon.area/8000)))
    xy = xy[shapely.contains_xy(polygon.buffer(-1.1), *xy.T)]
    if len(xy) < 32:
        return mesh, {"status":"sparse"}
    offsets = np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1]])
    cloud = xy[:,None,:] + offsets
    heights = survey.surface(cloud[:,:,0],cloud[:,:,1])
    current = mesh_heights(mesh,xy)
    eligible = (np.ptp(heights,axis=1)<1.5) & (np.abs(heights[:,0]-current)<2.5)
    eligible &= heights[:,0] > survey.ground(*xy.T)+1.4
    xy, actual, current = xy[eligible], heights[eligible,0], current[eligible]
    check = (np.floor(xy[:,0]/3)+np.floor(xy[:,1]/3)).astype(int)%4 == 0
    if check.sum()<8 or (~check).sum()<24:
        return mesh, {"status":"sparse"}
    candidate, _ = fit_mesh(mesh,xy[~check],actual[~check])
    predicted = mesh_heights(candidate, xy[check])
    improvement = np.mean(np.abs(current[check]-actual[check])-np.abs(predicted-actual[check]))
    if not np.isfinite(improvement) or improvement < .04:
        return mesh, {"status":"no_gain"}
    return candidate, {"status":"fitted","spatial_check_gain_m":float(improvement)}
