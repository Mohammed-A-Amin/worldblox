"""Try the same independently fitted frontage estimator on the RSF colonnade."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from pier_profile import fit
from returns_fit import extract
from terrace_rays import FLIGHTS
from worldblox.grid import Grid


def run():
    manifest=json.loads(Path('build/campus-rsf-gallery/manifest.json').read_bytes())
    feature=next(f for f in manifest['features'] if f['id']=='w24025442')
    profile=feature['pieces'][0]['mapped_colonnade']
    origin=np.array(profile['start']);basis=np.array(profile['basis'])
    length=profile['length_m']
    line=LineString([origin,origin+length*basis[:,0]])
    result={}
    for flight in FLIGHTS:
        p=extract(Grid(),line.buffer(6),flight,classes=(0,1,2,3,4,5,6,8),point_source_ids=True)
        st=(p[:,:2]-origin)@basis
        z=p[:,2]-profile['floor_m']
        near=(z>.45)&(z<2.5)&(st[:,0]>0)&(st[:,0]<length)&(st[:,1]>.5)&(st[:,1]<4.5)
        rows=np.column_stack((st[near],z[near],p[near,5]))
        model=fit(rows,length)
        result[flight]=dict(body_returns=len(rows),model=model,existing_piers=len(profile['piers']))
    return result


if __name__=='__main__':print(json.dumps(run(),indent=2))
