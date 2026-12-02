"""Test whether a solid panel below each measured cap would obstruct survey pulses."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh
from shapely.geometry import Polygon
from shapely.ops import unary_union

from covered_route_portals import FLIGHTS
from returns_fit import extract
from terrace_rays import visibility
from worldblox.grid import Grid


def check(package,edges):
    m=json.loads((package/'manifest.json').read_bytes());grid=Grid(m['bounds_wsen'])
    rows=json.loads(edges.read_bytes())
    area=unary_union([Polygon(r['outline']) for r in rows]).buffer(18)
    levels=[next(f['pieces'][0]['surveyed_roof_deck']['plane'][2] for f in m['features'] if f['id']==r['feature']) for r in rows]
    observations={}
    sc=trimesh.load_scene(package/'campus.glb',process=False)
    edge_mesh=_world_mesh(sc,[n for n in sc.graph.nodes_geometry if n.endswith('_deck_edge')],np.array(m['assembled_origin_east_up_south_m']))
    for flight in FLIGHTS:
        raw=extract(grid,area,flight,classes=(0,1,2,3,4,5,6,8),point_source_ids=True,gps_time=True)
        beams,stats=visibility(raw,np.median(levels))
        result=[]
        for r,level in zip(rows,levels):
            a,u,n=map(np.array,(r['a'],r['axis'],r['normal']))
            crossed=np.zeros(len(beams),bool)
            for h in np.arange(.20,r['rise']-.12,.04):
                xy=beams[:,:2]+(level+h-beams[:,2,None])*beams[:,3:5]-a
                s,t=xy@u,xy@n
                crossed|=(s>r['start']+.05)&(s<r['end']-.05)&(t>r['lo']+.025)&(t<r['hi']-.025)
            # Measure exported supports on the same rays that reject an opaque panel.
            test=beams[crossed]
            start_h=level+.16
            xy=test[:,:2]+(start_h-test[:,2,None])*test[:,3:5]
            eyes=np.column_stack((xy[:,0],np.full(len(test),start_h),xy[:,1]))
            direction=np.column_stack((test[:,3],np.ones(len(test)),test[:,4]))
            hits,ids,_=edge_mesh.ray.intersects_location(eyes,direction,multiple_hits=False) if len(eyes) else (np.empty((0,3)),[],[])
            occluded=int(np.sum(hits[:,1]<level+r['rise']-.12))
            result.append(dict(exported_support_obstructions=occluded,under_cap_rays=int(crossed.sum()),strips=len(np.unique(beams[crossed,5]))))
        observations[flight]=dict(beams=len(beams),segments=result)
    return observations


if __name__=='__main__':print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2))
