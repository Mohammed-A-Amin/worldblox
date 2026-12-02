"""Extend a deck to its measured edge when multiple transverse bands support the floor."""
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from shapely.geometry import Polygon,Point
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.experiment import mesh_heights
from covered_route_portals import FLIGHTS
from returns_fit import extract
from two_portal_passage import package_shell


def run(base,out,edges,sections):
    rows=json.loads(edges.read_bytes());records=json.loads(sections.read_bytes())
    m=json.loads((base/'manifest.json').read_bytes());g=Grid(m['bounds_wsen'])
    buildings,_,_=load_map(g,Path('.cache/osm'),building_passages=True)
    polys={fid:p for fid,p,_ in buildings}
    accepted=[]
    for v in records:
        r=next(r for r in rows if r['feature']==v['feature'] and abs(r['hi']/2+r['lo']/2-v['offset_m'])<1e-6 and r['start']==v['start'])
        a,u,n=map(np.array,(r['a'],r['axis'],r['normal']))
        mid=v['offset_m'];host=polys[r['feature']]
        if host.covers(Point(a+u*(r['start']+r['end'])/2+n*mid)):continue
        b=v['flights'][FLIGHTS[0]]
        if min(col['near_stations'] for col in b)<.6*v['stations'] or any(col['lower_stations']>.25*v['stations'] for col in b[:2]):continue
        # The lowest outer band can contain returns from the vertical edge.
        # Stop at the measured cap center rather than projecting farther out.
        poly=Polygon([a+s*u+t*n for s,t in [(r['start'],-np.sign(mid)*.10),(r['end'],-np.sign(mid)*.10),
                                              (r['end'],mid),(r['start'],mid)]])
        accepted.append((r,poly,host))
    if len(accepted)!=1:raise ValueError(f'Expected one experimental deck extension; found {len(accepted)}')
    r,poly,host=accepted[0]
    fit=next(f['pieces'][0]['surveyed_roof_deck'] for f in m['features'] if f['id']==r['feature'])
    piece=trimesh.creation.extrude_polygon(poly,.16)
    x,y,h=piece.vertices.T.copy();floor=(np.c_[x,y]-fit['center'])@fit['plane'][:2]+fit['plane'][2]
    piece.vertices=np.c_[x,floor+h-.16,y];piece.invert()
    p=extract(g,poly.difference(host),FLIGHTS[1],classes=(0,1,2,3,4,5,6,8))
    deck=(p[:,:2]-fit['center'])@fit['plane'][:2]+fit['plane'][2]
    p=p[(p[:,3]==p[:,4])&(abs(p[:,2]-deck)<.3)]
    grade=dict(outside_mapped_area_m2=poly.difference(host).area,held_returns=len(p),assumed_thickness_m=.16)
    def add(shell):
        mesh=trimesh.boolean.union([shell,piece],engine='manifold')
        for k,v in [('before',shell),('after',mesh)]:
            z=mesh_heights(v,p[:,:2]);grade[k]=dict(covered=int(np.isfinite(z).sum()),within_25cm=int((abs(z-p[:,2])<.25).sum()))
        return mesh
    package_shell(base,out,r['feature'],'measured_deck_lip',grade,add)
    return grade


if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
