"""Fit shared post spacing from middle-height echoes and score a separate flight."""
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon

from covered_route_portals import FLIGHTS
from returns_fit import extract
from worldblox.grid import Grid


def fit(base,edges):
    m=json.loads((base/'manifest.json').read_bytes());grid=Grid(m['bounds_wsen'])
    rows=json.loads(edges.read_bytes());observed=[]
    for r in rows:
        deck=next(f['pieces'][0]['surveyed_roof_deck'] for f in m['features'] if f['id']==r['feature'])
        samples=[]
        for flight in FLIGHTS:
            p=extract(grid,Polygon(r['outline']).buffer(.13),flight,classes=(0,1,2,3,4,5,6,8))
            z=p[:,2]-(p[:,:2]-deck['center'])@deck['plane'][:2]-deck['plane'][2]
            s=(p[:,:2]-r['a'])@r['axis']-r['start']
            # Limit each 8 cm station to one vote regardless of scan density.
            s=s[(z>.25)&(z<r['rise']-.22)&(s>=0)&(s<=r['end']-r['start'])]
            samples.append(np.unique(np.round(s/.08))*.08)
        observed.append(samples)
    train=[x for x,_ in observed]
    periods=np.arange(.8,3.001,.01)
    def amplitude(s,p):return np.mean(np.exp(2j*np.pi*s/p)) if len(s) else 0j
    def score(p):return sum(len(s)*abs(amplitude(s,p))**2 for s in train if len(s)>=8)
    scores=np.array([score(p) for p in periods]);idx=scores.argmax();p=periods[idx]
    def run_score(x):return max(sum(len(s)*abs(amplitude(s,k))**2 for s in x if len(s)>=8) for k in periods)
    rng=np.random.default_rng(18)
    # Preserve number of observed stations per 2 m segment to control for local visibility.
    null=[]
    for _ in range(60):
        mock=[]
        for s,r in zip(train,rows):
            lo=2*np.floor(s/2)
            mock.append(rng.uniform(lo,np.minimum(r['end']-r['start'],lo+2)))
        null.append(run_score(mock))
    result=[]
    for r,(x,y) in zip(rows,observed):
        phase=float(np.angle(amplitude(x,p))*p/(2*np.pi)%p)
        def residual(s):return abs((s-phase+p/2)%p-p/2)
        centers=np.arange(phase,r['end']-r['start'],p)
        result.append(dict(phase=phase,train=len(x),held=len(y),amplitude=abs(amplitude(x,p)),
                           held_within_15cm=int((residual(y)<.15).sum()),centers=centers.tolist()))
    return dict(spacing_m=p,score=scores[idx],null_p95=float(np.quantile(null,.95)),runs=result)


if __name__=='__main__':print(json.dumps(fit(*map(Path,sys.argv[1:])),indent=2))
