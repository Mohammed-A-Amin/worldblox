"""Fit an endpoint-constrained ramp when a flat passage cannot explain both approaches."""
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import substring
import trimesh

from covered_route_portals import FLIGHTS,route
from host_evidence import inspect
from two_portal_passage import cut_below_roof,package_shell


def anchor(rows):
    """Each station gets one vote, even if clutter produced many bands there."""
    observed = [row for row in rows if row]
    if not observed:
        return None
    candidates = [z for row in observed for z in row]
    def voters(z):
        nearest = [min(row, key=lambda h: abs(h-z)) for row in observed]
        return [h for h in nearest if abs(h-z) <= .15]
    votes = max((voters(z) for z in candidates), key=lambda v: (len(v), -np.std(v)))
    if len(votes) < max(2, len(observed)/2):
        return None
    return float(np.median(votes))


def fit_ramp(report, anchored=False):
    st=np.array(report['station_m']);inside=np.array(report['inside'])
    i,j=np.flatnonzero(inside)[[0,-1]]
    frac=np.clip((st-st[i])/(st[j]-st[i]),0,1)
    zones=np.select([st<st[i],st>st[j]],[-1,1],default=0)
    rows=report['flights'][FLIGHTS[0]]
    h=[[b['z_m'] for b in bands] for bands in rows]
    levels=[np.unique(np.round([z for n,row in enumerate(h) if zones[n]==k for z in row],2)) for k in (-1,1)]
    if anchored:
        modes = [anchor([row for row, zone in zip(h,zones) if zone == end]) for end in (-1,1)]
        if None in modes:
            return None
        levels = [[mode] for mode in modes]
    best=None
    for x in levels[0]:
        for y in levels[1]:
            if abs(x-y)>.10*(st[j]-st[i]):continue
            pred=x+(y-x)*frac
            err=np.array([min((abs(v-pred[k]) for v in row),default=1.) for k,row in enumerate(h)])
            support=[int(np.sum((err<.25)&(zones==k))) for k in (-1,0,1)]
            if min(support)<2 and not anchored:continue
            score=sum(np.mean(np.minimum(err[zones==k],.35)) for k in (-1,0,1))
            if best is None or score<best[0]:best=(score,x,y,support)
    if best is None:return None
    return dict(endpoint_m=list(best[1:3]),station_m=[float(st[i]),float(st[j])],support=best[3],mean_truncated_loss_m=best[0]/3)


def build(base,out,record,anchored=False):
    r=json.loads(record.read_bytes());model=fit_ramp(r,anchored)
    if model is None:raise ValueError('Unresolved ramp')
    grid,f,host=route(r['way'],r['building'])
    evidence=inspect(grid,host,np.mean(model['endpoint_m']),FLIGHTS[0])
    if evidence['known_fraction']>.6 and evidence['upper_fraction']<.05:raise ValueError('Survey did not resolve an elevated host')
    line=LineString(r['connected_centerline'])
    def floor(s):return np.interp(s,model['station_m'],model['endpoint_m'])
    width=f.geometry.area/f.centerline.length
    shape=f.geometry.union(line.buffer(width/2,cap_style='flat'))
    import shapely
    # Divide at short intervals so sloped floors track the polyline even around bends.
    parts=[]
    for k in np.arange(0,line.length,.5):
        sub=substring(line,k,min(line.length,k+.5))
        # Square ends overlap adjacent segments. Heights at shared locations use
        # exactly the same projected station, including outside the host shell.
        poly=sub.buffer(width/2+.01,cap_style='square').intersection(shape)
        solid=trimesh.creation.extrude_polygon(poly,2.65)
        x,s,h=solid.vertices.T.copy()
        stations=shapely.line_locate_point(line,shapely.points(x,s))
        solid.vertices=np.column_stack((x,h+floor(stations),s));solid.invert();parts.append(solid)
    result=package_shell(base,out,r['building'],'sloped_covered_path',dict(way=f.id,fit=model,survey_host=evidence),
                         lambda shell:cut_below_roof(shell,parts))
    m=json.loads((base/'manifest.json').read_bytes());origin=np.array(m['assembled_origin_east_up_south_m'])
    def at(s,h):
        p=line.interpolate(s);return (np.array([p.x,floor(s)+h,p.y])-origin).tolist()
    start,end=model['station_m']
    cams=[dict(eye=at(start-3,1.6),target=at(start+3,1.55)),dict(eye=at(end+2.7,1.6),target=at(end-2.5,1.55)),
          dict(eye=at(start+2,1.6),target=at(end+1,1.55))]
    (out/'cameras.json').write_text(json.dumps(cams))
    return dict(export=result,model=model)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','out','record'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--anchored', action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
