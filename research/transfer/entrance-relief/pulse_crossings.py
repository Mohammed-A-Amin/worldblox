"""Estimate where lower first returns crossed the candidate plane using nearby paired rays."""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree
from part_roof_heights import FLIGHTS


def strip_observations(cloud, origin, plane, outline):
    order=np.lexsort((cloud[:,3],cloud[:,6],cloud[:,5]))
    ordered=cloud[order]
    starts=np.r_[0, np.flatnonzero(np.any(np.diff(ordered[:,5:7],axis=0)!=0,axis=1))+1,len(ordered)]
    first,last=ordered[starts[:-1]],ordered[starts[1:]-1]
    drop=first[:,2]-last[:,2]
    complete=(first[:,3]==1)&(last[:,3]==first[:,4])&(np.diff(starts)==first[:,4])
    observed=shapely.contains_xy(outline,*first[:,:2].T)&(abs(first[:,2]-((first[:,:2]-origin)@plane[:2]+plane[2]))<.5)&(first[:,3]==1)
    strips={}
    for strip in np.unique(first[observed,5]):
        rays=complete&(first[:,5]==strip)&(drop>5)
        low=first[(first[:,3]==1)&(first[:,5]==strip)&(first[:,2]<plane[2]-2)]
        if rays.sum()<4 or not len(low):
            continue
        directions=(first[rays,:2]-last[rays,:2])/drop[rays,None]
        distance,indices=cKDTree(last[rays,:2]).query(low[:,:2],k=4)
        slope=np.median(directions[indices],axis=1)
        dz=((low[:,:2]-origin)@plane[:2]+plane[2]-low[:,2])/(1-slope@plane[:2])
        spread=np.max(np.linalg.norm(directions[indices]-slope[:,None,:],axis=2),axis=1)*dz
        valid=(distance[:,-1]<8)&(spread<.25)
        xy=(low[:,:2]+slope*dz[:,None])[valid]
        strips[int(strip)]=(first[observed & (first[:,5]==strip),:2], xy[shapely.contains_xy(outline,*xy.T)])
    return strips


def grade(cloud, origin, plane, outline):
    strips=strip_observations(cloud,origin,plane,outline)
    crossings=np.concatenate([miss for _,miss in strips.values()])
    hits=sum(len(hit) for hit,_ in strips.values())
    return dict(upper_first_hits=hits,estimated_lower_first_crossings=len(crossings),
                cells_with_lower_first_crossings=len(np.unique(np.floor(np.asarray(crossings).reshape(-1,2)*2),axis=0)))


if __name__=='__main__':
    d=Path('build/li-ka-roof-returns')
    fit=json.loads(Path('research/transfer/entrance-relief/pulse-roof-surface.json').read_bytes())
    print(json.dumps({f:grade(np.load(d/(f+'-pulse.npz'))['points'],np.array(fit['origin']),np.array(fit['plane']),
                              shapely.from_wkb((d/'pulse-upper-outline.wkb').read_bytes())) for f in FLIGHTS},indent=2))
