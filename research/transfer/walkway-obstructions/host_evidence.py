"""Check whether survey epochs actually observed an elevated host over a candidate passage."""
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box

from covered_route_portals import FLIGHTS
from returns_fit import extract
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def inspect(grid,footprint,level,flight):
    interior=footprint.buffer(-.5)
    points=extract(grid,interior,flight,classes=(0,1,2,3,4,5,6,8))
    if not len(points):return dict(cells=0,coherent_upper=0,known_fraction=0.,upper_fraction=0.)
    # First echoes distinguish open ground from an upper surface where last echoes
    # alone may penetrate a canopy. Use plan cells so scan density cannot dominate.
    first=points[points[:,3]==1]
    cells,ids,counts=np.unique(np.floor(first[:,:2]/2).astype(int),axis=0,return_inverse=True,return_counts=True)
    upper_count=0;low_count=0;n=0;area=0.;upper_area=0.
    for cell,group in zip(cells,np.split(first[np.argsort(ids)],np.cumsum(counts)[:-1])):
        if len(group)<4 or np.linalg.eigvalsh(np.cov(group[:,:2].T)).min()<.015:continue
        w,s=cell*2
        cell_area=box(w,s,w+2,s+2).intersection(interior).area
        if cell_area<=0:continue
        low,mid,high=np.quantile(group[:,2],[.1,.5,.9])
        n+=1;area+=cell_area
        if low>level+2.65 and high-low<1:
            upper_count+=1;upper_area+=cell_area
        if abs(mid-level)<1.5:low_count+=1
    return dict(cells=n,coherent_upper=upper_count,near_walking_level=low_count,known_fraction=area/interior.area,
                upper_fraction=upper_area/area if area else 0.)


def run():
    grid=Grid();b,_,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    sites=json.loads(Path(__file__).with_name('campus-linked-portal-screen.json').read_bytes())
    result=[]
    for site in sites:
        if not site['floor_model']:continue
        p=next(poly for fid,poly,t in b if fid==site['building'])
        level=site['floor_model']['floor_m']
        flights={flight:inspect(grid,p,level,flight) for flight in FLIGHTS}
        result.append(dict(name=site['name'],feature=site['building'],flights=flights))
    return result


if __name__=='__main__':print(json.dumps(run(),indent=2))
