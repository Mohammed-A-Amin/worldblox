"""Test two-portal floor fitting when OSM splits covered and exterior paths at the wall."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString,Point
from shapely.ops import substring

from covered_route_portals import scan,FLIGHTS
from two_portal_passage import fit
from sloped_passage import fit_ramp
from host_evidence import inspect
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def extension(endpoint,covered,host,features):
    choices=[]
    for f in features:
        if f.id==covered.id or not f.centerline or f.tags.get('highway') not in ('footway','pedestrian','path'):continue
        if f.tags.get('covered','no')!='no':continue
        coords=list(f.centerline.coords)
        if endpoint not in coords:continue
        i=coords.index(endpoint)
        for side in (coords[i:],coords[i::-1]):
            if len(side)<2:continue
            line=LineString(side)
            part=substring(line,0,min(8.,line.length))
            if part.length<2 or part.intersection(host.buffer(-.08)).length>.08:continue
            choices.append((f.id,list(part.coords)))
    if len(choices)==1:return choices[0]
    return None


def run():
    grid=Grid();buildings,sc,_=load_map(grid,Path('.cache/osm'),building_passages=True)
    result=[]
    for f in sc.features:
        l=f.centerline
        if l is None or l.is_ring or not grid.polygon.covers(l) or f.tags.get('covered','no')=='no' or f.tags.get('highway') not in ('footway','pedestrian','path'):continue
        for fid,p,tags in buildings:
            if l.intersection(p).length<8 or any(Point(e).distance(p.boundary)>.35 for e in (l.coords[0],l.coords[-1])):continue
            links=[extension(l.coords[i],f,p,sc.features) for i in (0,-1)]
            if not all(links):continue
            extended=LineString(links[0][1][::-1]+list(l.coords)[1:]+links[1][1][1:])
            report=scan(f.id,fid,extended)
            model=fit(report);obs={}
            if model:
                st=np.array(report['station_m']);inside=np.array(report['inside']);covered=st[inside]
                zones=np.select([st<covered.min(),st>covered.max()],[-1,1],default=0)
                for flight,bands in report['flights'].items():
                    hits=np.array([any(abs(b['z_m']-model['floor_m'])<.25 for b in cells) for cells in bands])
                    obs[flight]=[int((hits&(zones==z)).sum()) for z in (-1,0,1)]
            slope=fit_ramp(report,anchored=True)
            candidate=model or slope
            host_evidence={}
            if candidate:
                level=model['floor_m'] if model else np.mean(slope['endpoint_m'])
                host_evidence=inspect(grid,p,level,FLIGHTS[0])
            status='unresolved'
            if candidate and host_evidence['known_fraction']>.6:
                status='host_absent_or_level_unresolved' if host_evidence['upper_fraction']<.05 else 'candidate'
            result.append(dict(status=status,training_flight=FLIGHTS[0],host_evidence=host_evidence,anchored_profile=slope,way=f.id,name=tags.get('name'),building=fid,exterior_ways=[x[0] for x in links],
                               floor_model=model,support=obs))
    return result


if __name__=='__main__':print(json.dumps(run(),indent=2))
