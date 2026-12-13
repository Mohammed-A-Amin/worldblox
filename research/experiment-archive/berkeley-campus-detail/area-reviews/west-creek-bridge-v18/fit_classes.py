"""Inspect all LiDAR classifications and exact creek/approach height controls."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import laspy
import numpy as np
from scipy.spatial import cKDTree

from fit_deck import frame, PID
from screen import FLIGHTS,HERE
from worldblox.survey import GEODETIC_RADIUS,_mercator,_intersects


def crop(dataset):
    grid, org, length, axis, across=frame()
    A=np.array([org,org+axis*length]);b=(A.min(axis=0)-7,A.max(axis=0)+7)
    x,y=_mercator(*grid.lonlat(np.array(b)[:,0],np.array(b)[:,1]))
    bbox=(x.min(),y.min(),x.max(),y.max())
    cache=Path(".cache/worldblox/survey/raw")/dataset
    cube=json.loads((cache/"ept.json").read_bytes())["bounds"]
    paths=[p for p in (cache/"ept-data").glob("*.laz") if _intersects(p.stem,bbox,cube)]
    if not paths: return
    def run(path):
        las=laspy.read(path);x,y=np.asarray(las.x),np.asarray(las.y)
        m=(x>=bbox[0])&(x<=bbox[2])&(y>=bbox[1])&(y<=bbox[3])&(~np.asarray(las.withheld,dtype=bool))
        g=np.degrees(x[m]/GEODETIC_RADIUS),np.degrees(np.arctan(np.sinh(y[m]/GEODETIC_RADIUS)))
        xy=np.transpose(grid.project(*g))-org
        return np.c_[xy@axis,xy@across,np.asarray(las.z)[m],np.asarray(las.classification)[m]]
    with ThreadPoolExecutor(max_workers=5) as executor:
        out=np.concatenate(list(executor.map(run,paths)))
    np.savez_compressed(HERE/f"grinnell-{dataset}-all-classes.npz",points=out)
    print(dataset,len(out))
    s,o,h,c=out.T
    sel=(s>0)&(s<length)&(abs(o)<1.0)&(abs(h-(63.7232+.02287*s))<.20)
    print("class counts",*(np.unique(c[sel],return_counts=True)))
    for station in np.arange(-4,length+4,1):
        bins=[]
        for off in np.arange(-2,2.1,.5):
            mask=(abs(s-station)<.5)&(abs(o-off)<.25)
            middle=mask & (abs(h-(63.7232+.02287*s))<.20)
            hit=h[middle]
            ground=h[mask&(c==2)]
            bins.append(((len(hit),round(np.median(hit),2)) if len(hit) else None,
                         (len(ground),round(np.median(ground),2)) if len(ground) else None))
        print(station,bins)

if __name__=="__main__":
    for dataset in FLIGHTS+("CA_AlamedaCo_2_2021","CA_AlamedaCo_2006","ARRA-CA_SanFranCoast_2010"):
        crop(dataset)
