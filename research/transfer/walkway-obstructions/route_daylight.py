"""Use visible ground echoes behind the footprint edge to test open sides of a covered path."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString,Polygon
from shapely.ops import nearest_points

from covered_route_portals import FLIGHTS,route
from returns_fit import extract
from terrace_rays import visibility
from two_portal_passage import fit,package_shell,cut_below_roof
from worldblox.campus_building_grade import _world_mesh


def rays(grid,line,level,flight):
    raw=extract(grid,line.buffer(18),flight,classes=(0,1,2,3,4,5,6,8),point_source_ids=True,gps_time=True)
    beam,checks=visibility(raw,level)
    xy=beam[:,:2]+beam[:,3:5]*(level+1.45-beam[:,2,None])
    body=raw[(raw[:,2]>level+.50)&(raw[:,2]<level+2.45),:3]
    return xy,body,checks


def openings(line,host,xy,body):
    candidates=[]
    for a,b in zip(np.asarray(line.coords)[:-1],np.asarray(line.coords)[1:]):
        u=b-a;length=np.linalg.norm(u);u=u/length
        v=u[::-1]*[-1,1]
        for sign in (1,-1):
            n=sign*v
            s=(xy-a)@u;d=(xy-a)@n
            use=(d>-.3)&(d<5)&shapely.contains_xy(host.buffer(-.20),*xy.T)
            edges=np.arange(.15,length,.32)
            if len(edges)<5:continue
            ids=np.flatnonzero(np.histogram(s[use],edges)[0]>=3)
            for group in np.split(ids,1+np.flatnonzero(np.diff(ids)>1)):
                if len(group)<4:continue
                lo,hi=edges[group[0]],edges[group[-1]+1]
                center=a+(lo+hi)/2*u
                reach=LineString([center,center+n*8]).intersection(host).length
                if not .65<reach<5:continue
                # Stop at the first wall; ignore apparent openings over the back of the building.
                region=Polygon([a+x*u+y*n for x,y in ((lo,-.5),(hi,-.5),(hi,reach+.35),(lo,reach+.35))])
                occ=body[shapely.contains_xy(region,*body[:,:2].T)]
                # A vertical band of direct material echoes vetoes excavation around it.
                if len(occ):region=region.difference(shapely.union_all(shapely.buffer(shapely.points(occ[:,:2]),.24)))
                for piece in shapely.get_parts(region):
                    if piece.area>1.5 and piece.intersection(line.buffer(.6)).area>.4:
                        candidates.append(piece)
    return shapely.union_all(candidates)


def run(base,out,record,protect=False):
    report=json.loads(record.read_bytes());level=fit(report)['floor_m']
    grid,f,host=route(report['way'],report['building'])
    datasets=[rays(grid,f.centerline,level,k) for k in FLIGHTS]
    region=openings(f.centerline,host,*datasets[0][:2])
    if region.is_empty:raise ValueError('Insufficient opening evidence')
    solids=[]
    for poly in shapely.get_parts(region):
        # Simplify the surveyed obstacle buffers below the observation resolution.
        solid=trimesh.creation.extrude_polygon(poly.simplify(.035),2.65)
        x,s,y=solid.vertices.T.copy();solid.vertices=np.column_stack((x,level+y,s));solid.invert();solids.append(solid)
    package_shell(base,out,report['building'],'observed_open_frontage',dict(area_m2=region.area),
                  lambda shell:cut_below_roof(shell,solids) if protect else trimesh.boolean.difference([shell,*solids],engine='manifold'))
    manifest=json.loads((out/'manifest.json').read_bytes())
    owner=next(ff['owner'] for ff in manifest['features'] if ff['id']==report['building'])
    tile=next(t for t in manifest['tiles'] if t['id']==owner)
    origin=np.array(manifest['assembled_origin_east_up_south_m'])
    figures={}
    for folder in (base,out):
        sc=trimesh.load_scene(folder/tile['glb'],process=False)
        mesh=_world_mesh(sc,[n for n in sc.graph.nodes_geometry if ('_'+report['building']+'_') in n and n.endswith('_building')],origin+tile['translation_in_assembled_m'])
        local={}
        for flight,(xy,body,checks) in zip(FLIGHTS,datasets):
            mask=host.intersection(f.centerline.buffer(5)).buffer(-.10)
            xy=xy[shapely.contains_xy(mask,*xy.T)]
            pts=np.column_stack((xy[:,0],np.full(len(xy),level+1.45),xy[:,1]))
            occupied=np.concatenate([mesh.contains(p) for p in np.array_split(pts,max(1,len(pts)//512))]) if len(pts) else []
            body=body[shapely.contains_xy(mask,*body[:,:2].T)]
            dist=mesh.nearest.on_surface(body[:,[0,2,1]])[1] if len(body) else []
            local[flight]=dict(rays=len(xy),blocked=int(np.sum(occupied)),body_hits=len(body),near_surface=int(sum(np.array(dist)<.25)))
        figures[folder.name]=local
    target=region.representative_point()
    eye=f.centerline.interpolate(f.centerline.project(target)-2)
    boundary=nearest_points(host.boundary,target)[0]
    def at(p,h):return (np.array([p.x,level+h,p.y])-origin).tolist()
    cams=json.loads((base/'cameras.json').read_bytes())
    cams.append(dict(eye=at(eye,1.6),target=at(boundary,1.5)))
    (out/'cameras.json').write_text(json.dumps(cams))
    return dict(cut_area_m2=region.area,components=len(solids),readback=figures)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base','out','record'):p.add_argument(key,type=Path)
    p.add_argument('--protect',action='store_true')
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
