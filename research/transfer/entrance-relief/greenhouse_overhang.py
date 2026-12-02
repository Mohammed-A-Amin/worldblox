"""Reconstruct an elevated ledge beside a greenhouse from repeatable horizontal returns."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import Polygon
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from pulse_roof_surface import fit_surface
from part_roof_heights import FLIGHTS, Grid, extract
from worldblox.terrain import TerrainFaces


def trial(out):
    grid=Grid();base=Path('build/greenhouse-surveyed-ridges')
    row=json.loads(Path('research/transfer/entrance-relief/greenhouse-wall-returns.json').read_bytes())[0]
    a=np.array(row['start']);u=np.array(row['axis']);n=np.array([-u[1],u[0]])
    extent=row['length']
    region=Polygon([a+s*u+c*n for s,c in [(0,.05),(extent,.05),(extent,12),(0,12)]]).intersection(grid.polygon)
    tile=next(grid.tiles())
    ground=TerrainFaces(tile.polygon.bounds,np.load(base/'terrain/r00_c00.npy'))
    clouds=[]
    for f in FLIGHTS:
        cache=base/(f+'-oxford-ledge.npz')
        if not cache.exists():
            np.savez_compressed(cache,points=extract(grid,region,f,classes=tuple(range(32)),point_source_ids=True))
        clouds.append(np.load(cache)['points'])
    pri,held=clouds
    # Find the dominant above-ground band beside the wall.
    near=(pri[:,:2]-a)@n<2.5
    near&=(pri[:,2]-ground.height(pri[:,:2])>1.8)
    bins=np.arange(np.floor(pri[near,2].min())-.5,pri[near,2].max()+.5,.05)
    hist=gaussian_filter1d(np.histogram(pri[near,2],bins)[0].astype(float),1.5)
    level=float(bins[hist.argmax()]+.025)
    sample=pri[abs(pri[:,2]-level)<.20]
    center,plane,outline=fit_surface(sample)
    # Keep the connected surface that meets the mapped facade.
    pieces=[g for g in shapely.get_parts(outline) if g.area>1 and g.distance(shapely.LineString([a,a+u*extent]))<.6]
    surface=max(pieces,key=lambda g:g.area)
    projected=(np.asarray(surface.exterior.coords)-a)@n
    area=surface.area
    simple=surface.simplify(.12,preserve_topology=True).intersection(grid.polygon)
    out.mkdir(exist_ok=True)
    (out/'outline.wkb').write_bytes(simple.wkb)
    ref=held[shapely.contains_xy(simple,*held[:,:2].T)]
    pred=(ref[:,:2]-center)@plane[:2]+plane[2]
    return dict(level=level,center=center.tolist(),plane=plane.tolist(),area_m2=area,export_area_m2=simple.area,
                cross_range_m=[float(projected.min()),float(projected.max())],held_all=len(ref),
                held_within_25cm=int((abs(ref[:,2]-pred)<.25).sum()),held_below_1m=int((ref[:,2]<pred-1).sum()),
                samples=len(sample),strips=np.unique(sample[:,5]).tolist())


if __name__=='__main__':
    print(json.dumps(trial(Path(sys.argv[1])),indent=2))
