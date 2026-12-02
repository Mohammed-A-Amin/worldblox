"""Profile both exterior approaches to a covered way and locate observations along it."""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

from returns_fit import extract
from worldblox.grid import Grid
from worldblox.mapdata import load_map

FLIGHTS=('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')


def route(way,building):
    grid=Grid();buildings,sc,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    feature=next(f for f in sc.features if f.id==way)
    host=next(p for fid,p,_ in buildings if fid==building)
    return grid,feature,host


def scan(way,building,extended=None):
    grid,feature,host=route(way,building)
    line=feature.centerline if extended is None else extended
    stations=np.arange(.25,line.length,.5)
    xy=shapely.get_coordinates(shapely.line_interpolate_point(line,stations))
    covered=shapely.contains_xy(host,*xy.T)
    report=dict(way=way,building=building,station_m=stations.tolist(),inside=covered.tolist(),flights={})
    if extended is not None:report["connected_centerline"]=list(extended.coords)
    for flight in FLIGHTS:
        p=extract(grid,line.buffer(2),flight,classes=(0,1,2,3,4,5,6,8),point_source_ids=True)
        p=p[p[:,3]==p[:,4]]
        tree=cKDTree(p[:,:2]);rows=[]
        for ids in tree.query_ball_point(xy,.85):
            q=p[ids];q=q[np.argsort(q[:,2])]
            bands=[]
            for band in np.split(q,1+np.flatnonzero(np.diff(q[:,2])>.16)):
                if len(band)<3 or np.ptp(band[:,2])>.35:continue
                if np.linalg.eigvalsh(np.cov(band[:,:2].T)).min()<.006:continue
                bands.append(dict(n=len(band),z_m=float(np.median(band[:,2])),span_m=float(np.ptp(band[:,2]))))
            rows.append(bands)
        report['flights'][flight]=rows
    return report


if __name__=='__main__':
    import sys
    print(json.dumps(scan(*sys.argv[1:]),indent=2))
