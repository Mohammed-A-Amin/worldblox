"""Crop classified ground returns from cached EPT tiles overlapping a local rectangle."""
from pathlib import Path
import laspy
import numpy as np
from worldblox.survey import GEODETIC_RADIUS


def read_ground(grid,bounds,dataset):
    box=np.asarray(bounds).reshape(2,2)
    lon,lat=grid.lonlat(*box.T)
    mx=np.radians(lon)*GEODETIC_RADIUS
    my=np.arcsinh(np.tan(np.radians(lat)))*GEODETIC_RADIUS
    rows=[]
    for f in sorted((Path(".cache/worldblox/survey/raw")/dataset/"ept-data").glob("*.laz")):
        with laspy.open(f) as stream:
            lo,hi=stream.header.mins,stream.header.maxs
            if hi[0]<min(mx) or lo[0]>max(mx) or hi[1]<min(my) or lo[1]>max(my):continue
            las=stream.read()
        mask=(las.classification==2)&~np.asarray(las.withheld,bool)&(las.x>=min(mx))&(las.x<=max(mx))&(las.y>=min(my))&(las.y<=max(my))
        if mask.any():
            x,z=grid.project(np.degrees(np.asarray(las.x)[mask]/GEODETIC_RADIUS),
                             np.degrees(np.arctan(np.sinh(np.asarray(las.y)[mask]/GEODETIC_RADIUS))))
            rows.append(np.c_[x,z,np.asarray(las.z)[mask]])
    return np.vstack(rows) if rows else np.empty((0,3))
