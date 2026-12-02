"""Test whether the mapped deck edge ends short of a fitted raised band."""
import json
from pathlib import Path
import sys
import numpy as np
from shapely.geometry import Polygon
from covered_route_portals import FLIGHTS
from worldblox.grid import Grid
from returns_fit import extract


def run(base,edges):
    m=json.loads((base/'manifest.json').read_bytes());g=Grid(m['bounds_wsen'])
    results=[]
    for r in json.loads(edges.read_bytes()):
        fit=next(f['pieces'][0]['surveyed_roof_deck'] for f in m['features'] if f['id']==r['feature'])
        mid=(r['lo']+r['hi'])/2
        if abs(mid)<.16:continue
        a,u,n=map(np.array,(r['a'],r['axis'],r['normal']))
        xy=[a+s*u+t*n for s,t in [(r['start'],0),(r['end'],0),(r['end'],mid),(r['start'],mid)]]
        obs={}
        for flight in FLIGHTS:
            raw=extract(g,Polygon(xy),flight,classes=(0,1,2,3,4,5,6,8))
            p=raw[raw[:,3]==raw[:,4]]
            z=p[:,2]-(p[:,:2]-fit['center'])@fit['plane'][:2]-fit['plane'][2]
            s=(p[:,:2]-a)@u-r['start'];t=(p[:,:2]-a)@n/mid
            samples=[]
            for k in range(3):
                band=(t>k/3)&(t<(k+1)/3)
                near=band&(abs(z)<.16)
                lower=band&(z<-.4)
                samples.append(dict(near=len(s[near]),near_stations=len(np.unique(np.floor(s[near]/.65))),
                                   lower=len(s[lower]),lower_stations=len(np.unique(np.floor(s[lower]/.65)))))
            obs[flight]=samples
        results.append(dict(feature=r['feature'],start=r['start'],span_m=r['end']-r['start'],offset_m=mid,stations=r['stations'],flights=obs))
    return results


if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
