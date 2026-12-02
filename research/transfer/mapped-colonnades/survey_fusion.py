"""Extend a connected landing where an older flight independently observed its surface."""
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree


def blocks(xy):
    # Keep all echoes in each 1.2 m square together.
    indices = np.floor(xy/1.2).astype(int)
    return (indices[:,0]+indices[:,1])%3


def extend(xy, heights, valid, older):
    initial = valid.copy()
    known = xy[valid.ravel()]
    distances, indices = cKDTree(known).query(older[:,:2])
    matched = distances < .26
    if matched.sum()<30:
        return None
    residuals = heights[valid][indices[matched]] - older[matched,2]
    shift = float(np.median(residuals))
    if abs(shift)>.25 or np.median(abs(residuals-shift))>.08:
        return None
    tree = cKDTree(older[:,:2])
    for i,j in np.argwhere(~valid):
        center=xy[i*valid.shape[1]+j]
        ids=tree.query_ball_point(center,1.55)
        if len(ids)<4:
            continue
        delta=older[ids,:2]-center
        angles=np.sort(np.arctan2(delta[:,1],delta[:,0]))
        if np.max(np.diff(np.r_[angles,angles[0]+2*np.pi]))>=np.pi:
            continue
        design=np.column_stack((delta,np.ones(len(ids))))
        z=older[ids,2]+shift
        plane=np.linalg.lstsq(design,z,rcond=None)[0]
        if np.linalg.norm(plane[:2])>.12 or np.max(abs(design@plane-z))>.085:
            continue
        heights[i,j]=plane[2]
        valid[i,j]=True
    components,_=label(valid)
    valid &= np.isin(components,np.unique(components[initial]))
    return shift
