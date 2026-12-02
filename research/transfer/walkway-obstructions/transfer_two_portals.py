"""Screen other tagged campus ways for two exposed approaches and a shared measured floor."""
import json
from pathlib import Path

import numpy as np

from covered_route_portals import scan,FLIGHTS
from two_portal_passage import fit
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def run():
    buildings,sc,_=load_map(Grid(),Path('.cache/osm'),building_passages=True)
    result=[]
    for f in sc.features:
        line=f.centerline
        if line is None or f.tags.get('covered','no')=='no' or f.tags.get('highway') not in {'footway','path','pedestrian'}:continue
        for fid,poly,tags in buildings:
            if line.distance(poly)>0:continue
            interior=line.intersection(poly)
            if interior.geom_type!='LineString' or interior.length<5:continue
            exterior=line.difference(poly)
            if exterior.geom_type!='MultiLineString' or len(exterior.geoms)!=2 or min(x.length for x in exterior.geoms)<1.8:continue
            report=scan(f.id,fid)
            model=fit(report)
            row=dict(way=f.id,building=fid,name=tags.get('name'),interior_m=interior.length,fit=model)
            if model:
                st=np.array(report['station_m']);inside=np.array(report['inside'])
                observed=[any(abs(b['z_m']-model['floor_m'])<.25 for b in bands) for bands in report['flights'][FLIGHTS[1]]]
                limits=st[inside]
                zones=np.select([st<limits.min(),st>limits.max()],[-1,1],default=0)
                row['older_within_25cm']=[int(np.sum(np.array(observed)&(zones==z))) for z in (-1,0,1)]
            result.append(row)
    return result


if __name__=='__main__':print(json.dumps(run(),indent=2))
