"""Fit a roof layer from upper echoes and check pulse continuations in two surveys."""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import Delaunay

from part_roof_heights import FLIGHTS, Grid, extract, load_map


def fit_surface(samples):
    # Use local support triangles so the candidate boundary can have voids and concavities.
    xy = samples[:, :2]
    origin = xy.mean(axis=0)
    design = np.column_stack((xy - origin, np.ones(len(xy))))
    keep = np.ones(len(samples), bool)
    for _ in range(3):
        plane = np.linalg.lstsq(design[keep], samples[keep, 2], rcond=None)[0]
        residual = samples[:, 2] - design @ plane
        keep = abs(residual) < .22
    cells = np.unique(np.floor(xy[keep] * 5).astype(int), axis=0)
    sites = (cells + .5) / 5
    triangles = sites[Delaunay(sites).simplices]
    edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    outline = shapely.union_all(shapely.polygons(triangles[edges.max(axis=1) < .65]))
    return origin, plane, outline


def check(cloud, poly, surface, level):
    origin, plane, outline = surface
    # Exact timestamp and source strip identify pulses. Reject incomplete or ambiguous sequences.
    by_key = np.lexsort((cloud[:, 3], cloud[:, 6], cloud[:, 5]))
    ordered = cloud[by_key]
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(ordered[:, 5:7], axis=0) != 0, axis=1)) + 1, len(ordered)]
    first = ordered[starts[:-1]]
    targets = (abs(first[:, 2] - level) < .5) & shapely.contains_xy(poly, *first[:, :2].T) & (first[:, 3] == 1)
    upper = first[targets]
    inside = shapely.covers(outline, shapely.points(upper[:, :2]))
    expected = (upper[:, :2] - origin) @ plane[:2] + plane[2]
    pairs = []
    complete = 0
    for j in np.flatnonzero(targets & (first[:, 4] > 1)):
        run = ordered[starts[j]:starts[j+1]]
        if len(run) != run[0, 4] or not np.all(run[:, 4] == len(run)) or not np.array_equal(run[:, 3],np.arange(1,len(run)+1)):
            continue
        complete += 1
        if run[0, 2] - run[-1, 2] > 2:
            pairs.append(run[[0,-1]])
    pairs = np.asarray(pairs)
    result = dict(first_upper=len(upper), in_outline=int(inside.sum()), aligned_25cm=int((inside & (abs(expected-upper[:, 2])<.25)).sum()),
                  multi_upper=int((upper[:,4]>1).sum()), complete_multi=complete, paired_drop_over_2m=len(pairs))
    if len(pairs):
        result.update(median_drop_m=float(np.median(pairs[:,0,2]-pairs[:,1,2])),
                      median_horizontal_travel_m=float(np.median(np.linalg.norm(pairs[:,0,:2]-pairs[:,1,:2],axis=1))),
                      last_height_quartiles_m=np.quantile(pairs[:,1,2],[.25,.5,.75]).tolist())
    return result


def main():
    grid=Grid()
    poly=next(p for fid,p,_ in load_map(grid,Path('.cache/osm'))[0] if fid=='w669491486')
    folder=Path('build/li-ka-roof-returns')
    clouds=[]
    for flight in FLIGHTS:
        cache=folder/(flight+'-pulse.npz')
        if not cache.exists():
            np.savez_compressed(cache,points=extract(grid,poly.buffer(15),flight,classes=tuple(range(32)),point_source_ids=True,gps_time=True))
        clouds.append(np.load(cache)['points'])
    level=max(json.loads(Path('research/transfer/entrance-relief/li-ka-auto-layers.json').read_text())['selection']['upper_levels_m'])
    primary=clouds[0]
    sample=primary[(abs(primary[:,2]-level)<.36) & shapely.contains_xy(poly,*primary[:,:2].T)]
    origin,plane,outline=fit_surface(sample)
    (folder/'pulse-upper-outline.wkb').write_bytes(outline.wkb)
    result=dict(origin=origin.tolist(),plane=plane.tolist(),area_m2=outline.area,
                surveys={f:check(c,poly,(origin,plane,outline),level) for f,c in zip(FLIGHTS,clouds)})
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
