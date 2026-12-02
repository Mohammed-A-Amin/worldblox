"""Reconstruct short visible ray segments above observed terrace returns, by flight strip."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from returns_fit import extract
from worldblox.grid import Grid
from worldblox.mapdata import load_map

FLIGHTS=('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')


def visibility(cloud,level):
    if not len(cloud):return np.empty((0,7)),{}
    order=np.lexsort((cloud[:,3],cloud[:,6],cloud[:,5]))
    p=cloud[order]
    starts=np.r_[0,np.flatnonzero(np.any(np.diff(p[:,5:7],axis=0)!=0,axis=1))+1,len(p)]
    first,last=p[starts[:-1]],p[starts[1:]-1]
    drop=first[:,2]-last[:,2]
    complete=(first[:,3]==1)&(last[:,3]==first[:,4])&(np.diff(starts)==first[:,4])&(drop>5)
    rows=[];checks={}
    for strip in np.unique(first[:,5]):
        mask=complete&(first[:,5]==strip)
        if mask.sum()<6:continue
        xy=last[mask,:2];slopes=(first[mask,:2]-xy)/drop[mask,None]
        times=last[mask,6]
        # Distant passes over the same ground can have opposing look directions.
        def coordinates(points):
            return np.column_stack((points[:,:2],(points[:,6]-times.min())*70.))
        query=coordinates(last[mask])
        tree=cKDTree(query)
        # Leave each paired pulse out to measure angular interpolation locally.
        vd,ix=tree.query(query,k=5)
        err=np.linalg.norm(np.median(slopes[ix[:,1:]],axis=1)-slopes,axis=1)*2
        candidates=first[(first[:,5]==strip)&(first[:,3]==1)&(abs(first[:,2]-level)<.18)]
        if not len(candidates):continue
        dist,near=tree.query(coordinates(candidates),k=4)
        slope=np.median(slopes[near],axis=1)
        spread=np.max(np.linalg.norm(slopes[near]-slope[:,None],axis=2),axis=1)
        ok=(dist[:,-1]<12)&(spread<.08)
        valid=(vd[:,-1]<12)&(np.max(np.linalg.norm(slopes[ix[:,1:]]-np.median(slopes[ix[:,1:]],axis=1)[:,None],axis=2),axis=1)<.08)
        checks[int(strip)]=dict(validated=int(valid.sum()),qualified_p90_m=float(np.quantile(err[valid],.9)) if valid.any() else None,paired=len(xy),p90_error_at_2m_m=float(np.quantile(err,.9)),qualified=int(ok.sum()))
        rows.extend(np.column_stack((candidates[ok,:3],slope[ok],candidates[ok,5:7])))
    return np.asarray(rows).reshape(-1,7),checks


def run():
    root=Path('build/evans-terrace-rays');root.mkdir(exist_ok=True)
    grid=Grid();_,sc,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    ring=next(f.centerline for f in sc.features if f.id=='w1365665765')
    level=next(iter(json.loads(Path('research/transfer/walkway-obstructions/evans-flush-grade.json').read_bytes()).values()))['terrace_consensus']['elevation_m']
    result={}
    for flight in FLIGHTS:
        cloud=extract(grid,ring.buffer(25),flight,classes=(0,1,2,3,4,5,6,8),point_source_ids=True,gps_time=True)
        rays,checks=visibility(cloud,level)
        np.savez_compressed(root/(flight+'.npz'),rays=rays,body=cloud[(cloud[:,2]>level+.45)&(cloud[:,2]<level+2.5),:3])
        result[flight]=checks
    return result


if __name__=='__main__':print(json.dumps(run(),indent=2))
