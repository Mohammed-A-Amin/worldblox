"""Measure recurrent horizontal surfaces along each side of a mapped covered ring."""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from returns_fit import extract
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def scan():
    grid=Grid()
    buildings,sc,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    ring=next(f.centerline for f in sc.features if f.id=='w1365665765')
    poly=Polygon(ring)
    # Use a world-aligned index but report cell positions in route coordinates.
    footprint=next(p for fid,p,_ in buildings if fid=='r6411209')
    stair=next(f.centerline for f in sc.features if f.id=='w1381840388')
    origin=np.array(stair.coords[0])
    axis=np.diff(stair.coords,axis=0)[0]/stair.length
    tangent=axis[::-1]*[-1,1]
    trials={}
    for flight in ('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'):
        p=extract(grid,ring.buffer(10),flight,classes=(0,1,2,6,8))
        p=p[(p[:,3]==p[:,4]) & (p[:,2]>90) & (p[:,2]<111),:3]
        idx=np.floor(p).astype(int)
        # Bin xy first, then split height modes to preserve overlapping levels.
        _,order,counts=np.unique(idx[:,:2],axis=0,return_inverse=True,return_counts=True)
        cells=[]
        for points in np.split(p[np.argsort(order)],np.cumsum(counts)[:-1]):
            q=points[np.argsort(points[:,2])]
            for cluster in np.split(q,np.where(np.diff(q[:,2])>.13)[0]+1):
                if len(cluster)<3 or np.ptp(cluster[:,2])>.18:continue
                xy=cluster[:,:2].mean(axis=0)
                if np.linalg.eigvalsh(np.cov(cluster[:,:2].T)).min()<.007:continue
                rel=xy-origin
                cells.append([*xy,np.median(cluster[:,2]),rel@axis,rel@tangent,len(cluster)])
        data=np.array(cells)
        nearest={}
        for z in (101.09,102.11,103.03,104.5):
            close=data[abs(data[:,2]-z)<.25]
            if len(close):
                best=close[np.argmin(np.linalg.norm(close[:,:2]-origin,axis=1))]
                nearest[str(z)]=dict(distance_m=float(np.linalg.norm(best[:2]-origin)),cell=best.tolist())
        sides={}
        points=shapely.points(data[:,:2])
        outer=~shapely.contains_xy(poly,*data[:,:2].T)
        for label,mask in [('near_ring',shapely.distance(points,ring)<1.3),('footprint_lip',outer&(shapely.distance(points,footprint.exterior)<1.5)),('near_joint',np.linalg.norm(data[:,:2]-origin,axis=1)<12)]:
            subset=data[mask]
            heights=np.round(subset[:,2]*4)/4
            bins,ns=np.unique(heights,return_counts=True)
            sides[label]=[[float(bins[i]),int(ns[i])] for i in np.argsort(ns)[::-1][:10]]
        trials[flight]=dict(cells=data.round(3).tolist(),nearest=nearest,modes=sides)
    return trials


if __name__=='__main__':print(json.dumps(scan(),separators=(',',':')))
