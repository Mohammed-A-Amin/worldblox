"""Fit repeated narrow raised bands along surveyed deck edges; cross-check another flight."""
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Point, Polygon
from scipy.spatial import cKDTree

from covered_route_portals import FLIGHTS
from returns_fit import extract
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def sections(points,a,u,n,length,fit):
    delta=points[:,:2]-a
    s=delta@u
    lateral=delta@n
    z=points[:,2]-(points[:,:2]-fit['center'])@fit['plane'][:2]-fit['plane'][2]
    take=(s>=0)&(s<length)&(abs(lateral)<.85)&(z>.28)&(z<1.85)
    return np.column_stack((s[take],lateral[take],z[take]))


def find_runs(data,length):
    bins=np.arange(.3,1.84,.06)
    cells=[data[(data[:,0]>=s)&(data[:,0]<s+.65)] for s in np.arange(0,length,.65)]
    # A station votes for each plausible height only once.
    votes=np.array([[np.count_nonzero(abs(cell[:,2]-z)<.08)>=3 for z in bins] for cell in cells])
    if not votes.any():return []
    z=bins[votes.sum(axis=0).argmax()]
    rows=[]
    for i,cell in enumerate(cells):
        band=cell[abs(cell[:,2]-z)<.09]
        if len(band)<3:continue
        lo,hi=np.quantile(band[:,1],[.10,.90])
        if hi-lo>.65:continue
        rows.append([i,lo,hi,np.median(band[:,2])])
    if not rows:return []
    rows=np.asarray(rows)
    cuts=(np.diff(rows[:,0])>1)|(abs(np.diff(rows[:,1:3].mean(axis=1)))>.25)
    runs=[]
    for group in np.split(rows,np.flatnonzero(cuts)+1):
        if len(group)<5:continue
        lo,hi=np.median(group[:,1:3],axis=0)
        if hi-lo<.035:continue
        runs.append(dict(start=float(group[0,0]*.65),end=float(min(length,(group[-1,0]+1)*.65)),
                         lo=lo,hi=hi,rise=float(np.median(group[:,3])),stations=len(group)))
    return runs


def run(base):
    m=json.loads((base/'manifest.json').read_bytes())
    grid=Grid(m['bounds_wsen']);buildings,_,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    geometries={fid:p for fid,p,tags in buildings}
    runs=[]
    for feature in m['features']:
        fit=feature['pieces'][0].get('surveyed_roof_deck')
        if not fit:continue
        poly=geometries[feature['id']]
        clouds=[extract(grid,poly.boundary.buffer(1.2),k,classes=(0,1,2,3,4,5,6,8)) for k in FLIGHTS]
        for ring in (poly.exterior,*poly.interiors):
            for a,b in zip(np.array(ring.coords)[:-1],np.array(ring.coords)[1:]):
                length=np.linalg.norm(b-a)
                if length<3.2:continue
                u=(b-a)/length;n=u[::-1]*[-1,1]
                train,held=[sections(p,a,u,n,length,fit) for p in clouds]
                for r in find_runs(train,length):
                    # Compare against all elevated returns in the search corridor
                    # so selecting a narrow cap cannot inflate its measured coverage.
                    v=held[(held[:,0]>=r['start'])&(held[:,0]<r['end'])]
                    hit=v[(v[:,1]>=r['lo']-.10)&(v[:,1]<=r['hi']+.10)&(abs(v[:,2]-r['rise'])<.15)]
                    strip=Polygon([a+s*u+t*n for s,t in [(r['start'],r['lo']),(r['end'],r['lo']),(r['end'],r['hi']),(r['start'],r['hi'])]])
                    r.update(feature=feature['id'],a=a.tolist(),axis=u.tolist(),normal=n.tolist(),outline=list(strip.exterior.coords),
                             held_returns=len(v),near_cap=len(hit),held_stations=len(np.unique(np.floor((hit[:,0]-r['start'])/.65))))
                    runs.append(r)
    return runs


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
