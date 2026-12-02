"""Derive repeatable planar roof observations from single and last pulse returns."""
import json
from pathlib import Path

import laspy
import numpy as np
import shapely
from scipy.spatial import cKDTree

from worldblox.survey import GEODETIC_RADIUS, _intersects, _mercator


def extract(grid, poly, dataset, classes=(0,1,6), *, point_source_ids=False, intensity=False, gps_time=False):
    raw = Path('.cache/worldblox/survey/raw') / dataset
    cube = json.loads((raw/'ept.json').read_bytes())['bounds']
    w,n,e,s = poly.bounds
    x,y = _mercator(*grid.lonlat(np.array([w,e]),np.array([n,s])))
    bounds = (min(x)-1,min(y)-1,max(x)+1,max(y)+1)
    rows = []
    for path in sorted((raw/'ept-data').glob('*.laz')):
        if not _intersects(path.stem,bounds,cube):
            continue
        cloud = laspy.read(path, laz_backend=laspy.LazBackend.Lazrs)
        east,south = grid.project(np.degrees(np.asarray(cloud.x)/GEODETIC_RADIUS),
                                  np.degrees(np.arctan(np.sinh(np.asarray(cloud.y)/GEODETIC_RADIUS))))
        keep = shapely.contains_xy(poly,east,south) & ~np.asarray(cloud.withheld,dtype=bool)
        keep &= np.isin(np.asarray(cloud.classification),classes)
        fields = [east[keep], south[keep], np.asarray(cloud.z)[keep],
                  np.asarray(cloud.return_number)[keep], np.asarray(cloud.number_of_returns)[keep]]
        if point_source_ids:
            fields.append(np.asarray(cloud.point_source_id)[keep])
        if intensity:
            fields.append(np.asarray(cloud.intensity)[keep])
        if gps_time:
            fields.append(np.asarray(cloud.gps_time)[keep])
        rows.append(np.column_stack(fields))
    return np.concatenate(rows) if rows else np.empty((0, 5 + int(point_source_ids) + int(intensity) + int(gps_time)))


def planar_cells(points):
    # A low planar layer can survive leaves above. Require support across both horizontal axes.
    last = points[points[:,3]==points[:,4],:3]
    tree = cKDTree(last[:,:2])
    centers = np.unique(np.floor(last[:,:2]),axis=0)+.5
    output = []
    for center,indices in zip(centers,tree.query_ball_point(centers,1.45)):
        if len(indices)<8:
            continue
        around = last[indices]
        delta = around[:,:2]-center
        design = np.column_stack((delta,np.ones(len(delta))))
        model = np.linalg.lstsq(design,around[:,2],rcond=None)[0]
        for _ in range(3):
            keep = abs(around[:,2]-design@model)<.28
            if keep.sum()<8:
                break
            model = np.linalg.lstsq(design[keep],around[keep,2],rcond=None)[0]
        keep = abs(around[:,2]-design@model)<.20
        if keep.mean()<.65 or keep.sum()<8 or np.linalg.norm(model[:2])>1.6:
            continue
        if np.linalg.eigvalsh(np.cov(delta[keep].T)).min()<.12:
            continue
        output.append([*center,model[2],*model[:2]])
    return np.asarray(output).reshape(-1,5)


def sample(cells,x,z):
    xy = np.column_stack((np.ravel(x),np.ravel(z)))
    if not len(cells):
        return np.full(np.shape(x),np.nan)
    dist,idx = cKDTree(cells[:,:2]).query(xy)
    val = cells[idx,2]+((xy-cells[idx,:2])*cells[idx,3:]).sum(axis=1)
    return np.where(dist<2,val,np.nan).reshape(np.shape(x))


def screened_fill(cells, x, z, measured, surface):
    """Admit a gap return if nearby roof planes predict it or its local returns form a plane."""
    xy = np.column_stack((np.ravel(x), np.ravel(z)))
    out = measured.copy().ravel()
    gaps = np.flatnonzero(~np.isfinite(out))
    if not len(gaps):
        return measured
    query = xy[gaps]
    dist, index = cKDTree(cells[:,:2]).query(query, k=4)
    neighbors = cells[index]
    estimates = neighbors[:,:,2] + ((query[:,None,:]-neighbors[:,:,:2])*neighbors[:,:,3:]).sum(axis=2)
    predicted = np.median(estimates, axis=1)
    nearest = surface(*query.T)
    supported = (dist[:,-1] <= 6) & (np.ptp(estimates,axis=1) <= 1) & (abs(nearest-predicted) <= 1)
    # Beyond the extrapolation range, check bilateral slope consistency along four axes.
    smooth = np.ones(len(query),dtype=bool)
    for dx,dz in [(1,0),(0,1),(1,1),(1,-1)]:
        left = surface(query[:,0]-dx,query[:,1]-dz)
        right = surface(query[:,0]+dx,query[:,1]+dz)
        smooth &= (abs(left+right-2*nearest)<.35) & (abs(left-right)<3*np.hypot(dx,dz))
    accepted = supported | ((dist[:,0]>6) & smooth)
    out[gaps[accepted]] = nearest[accepted]
    return out.reshape(measured.shape)
