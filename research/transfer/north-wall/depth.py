"""Estimate signed wall setbacks independently from two airborne surveys in 3 m segments."""
import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from worldblox.grid import Grid
sys.path.append(str(Path(__file__).resolve().parents[1]/'return-roofs'))
from returns_fit import extract


def run(out):
    info=json.loads((out/'profile.json').read_bytes())
    a,b,n=[np.array(info[k]) for k in ('a','b','normal')]
    length=np.linalg.norm(b-a)
    u=(b-a)/length
    grid=Grid(json.loads(Path('build/berkeley-rooftop-pool-regeneration/manifest.json').read_bytes())['bounds_wsen'])
    role_data={}
    for role,dataset in [('primary','CA_AlamedaCo_3_2021'),('reference','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
        pts=extract(grid,LineString([a,b]).buffer(3),dataset,point_source_ids=True)
        station=(pts[:,:2]-a)@u
        depth=(pts[:,:2]-a)@n
        z=pts[:,2]
        rows=[]
        for start in np.arange(0,length-2.5,3):
            use=(station>=start)&(station<start+3)
            roof=use&(depth<-.85)&(depth>-2.5)
            if roof.sum()<10:continue
            top=np.percentile(z[roof],90)
            wall=use&(z>top-4)&(z<top-1)&(abs(depth)<1.8)
            bins=np.arange(-1.8,1.81,.10)
            counts,_=np.histogram(depth[wall],bins)
            i=int(counts.argmax())
            plane=wall&(depth>=bins[i])&(depth<bins[i+1])
            supported=bool(counts[i]>=6 and np.ptp(z[plane])>1 and np.ptp(station[plane])>1)
            if supported:
                rows.append(dict(start_m=float(start),depth_m=float(np.median(depth[plane])),points=int(plane.sum()),strips=len(np.unique(pts[plane,5]))))
        role_data[role]=rows
    role_data['matched']=[dict(start_m=p['start_m'],primary_m=p['depth_m'],reference_m=r['depth_m'])
                           for p in role_data['primary'] for r in role_data['reference']
                           if p['start_m']==r['start_m'] and abs(p['depth_m']-r['depth_m'])<=.2]
    print(json.dumps(role_data,indent=2))


if __name__=='__main__':run(Path(sys.argv[1]))
