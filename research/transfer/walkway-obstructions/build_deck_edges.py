"""Construct a measured deck-edge cap and uprights where intermediate echoes recur."""
import json
from pathlib import Path
import sys

import numpy as np
import trimesh
from shapely.geometry import LineString,Point,Polygon,box
from shapely.ops import nearest_points
from worldblox.mapdata import load_map

from covered_route_portals import FLIGHTS
from returns_fit import extract
from worldblox.grid import Grid
from worldblox.export import linear_colors
from package_measured_approach import package


def build(base,out,rows_file,cache,estimated_posts=False,side_mounts=False):
    cache.mkdir(parents=True,exist_ok=False)
    rows=json.loads(rows_file.read_bytes())
    m=json.loads((base/'manifest.json').read_bytes());grid=Grid(m['bounds_wsen'])
    origin=np.array(m['assembled_origin_east_up_south_m'])
    buildings,_,_=load_map(grid,Path(".cache/osm"),building_passages=True)
    footprints={fid:poly for fid,poly,_ in buildings}
    files=[];report=[];views=[]
    for i,r in enumerate(rows):
        fit=next(f['pieces'][0]['surveyed_roof_deck'] for f in m['features'] if f['id']==r['feature'])
        a,u,n=map(np.array,(r['a'],r['axis'],r['normal']))
        def deck(xy):return (xy-fit['center'])@fit['plane'][:2]+fit['plane'][2]
        poly=Polygon(r['outline'])
        clouds=[extract(grid,poly.buffer(.08),flight,classes=(0,1,2,3,4,5,6,8)) for flight in FLIGHTS]
        primary=clouds[0];s=(primary[:,:2]-a)@u;z=primary[:,2]-deck(primary[:,:2])
        # A post needs echoes at two distinct intermediate heights within a narrow span.
        mid=(z>.22)&(z<r['rise']-.23)&(s>=r['start'])&(s<=r['end'])
        locations=[]
        for st in sorted(s[mid]):
            sample=mid&(abs(s-st)<.09)
            if sample.sum()>=3 and np.ptp(z[sample])>.28:
                locations.append(float(np.median(s[sample])))
        clusters=np.split(locations,np.flatnonzero(np.diff(locations)>.18)+1)
        solids=[(poly,r['rise']-.09,r['rise']+.025)]
        measured_centers=[float(np.median(c)) for c in clusters if len(c)]
        positions=list(measured_centers)
        if estimated_posts:
            # Explicit visual prior. Keep measured supports; subdivide unsupported
            # spans, letting nearby intermediate echoes adjust each proposed post.
            anchors=sorted([r['start']+.06,*measured_centers,r['end']-.06])
            positions=list(anchors)
            for left,right in zip(anchors,anchors[1:]):
                for proposed in np.linspace(left,right,1+int(np.ceil((right-left)/2.4)))[1:-1]:
                    nearby=s[mid & (abs(s-proposed)<.22)]
                    positions.append(float(np.median(nearby)) if len(nearby) else float(proposed))
        post_count=0;mounts=[]
        for x in positions:
            post=Polygon([a+v*u+t*n for v,t in [(x-.04,r['lo']),(x+.04,r['lo']),(x+.04,r['hi']),(x-.04,r['hi'])]])
            center=Point(a+x*u+(r['lo']+r['hi'])/2*n)
            host=footprints[r['feature']]
            if side_mounts and not host.covers(center):
                _,target=nearest_points(center,host.buffer(-.12))
                arm=LineString([center,target]).buffer(.045,cap_style='square')
                solids.append((arm,-.15,-.07))
                mounts.append(dict(tip=list(target.coords[0]),reach=center.distance(target)))
                foot=-.15
            else:
                foot=-.015
            solids.append((post.intersection(poly),foot,r['rise']))
            post_count+=1
        added=[]
        for tile in m['tiles']:
            boundary=box(*tile['bounds_east_south_m']);parts=[]
            for outline,lower,upper in solids:
                piece=outline.intersection(boundary)
                if piece.area<.0005:continue
                mesh=trimesh.creation.extrude_polygon(piece,upper-lower)
                x,y,h=mesh.vertices.T.copy()
                mesh.vertices=np.column_stack((x,deck(np.column_stack((x,y)))+lower+h,y))-origin
                mesh.invert();parts.append(mesh)
            if not parts:continue
            mesh=trimesh.boolean.union(parts,engine='manifold') if len(parts)>1 else parts[0]
            mesh.visual.vertex_colors=linear_colors(np.array([[112,109,101,255]],dtype='uint8'))[0]
            path=cache/f"edge-{i}-{tile['id']}.glb";mesh.export(path);files.append(path);added.append(mesh)
        held=clouds[1];heights=held[:,2]-deck(held[:,:2]);keep=(heights>.3)&(heights<1.6)
        held=held[keep];heights=heights[keep]
        points=held[:,[0,2,1]]-origin
        distances=trimesh.util.concatenate(added).nearest.on_surface(points)[1] if len(points) else []
        report.append(dict(run=i,length_m=r['end']-r['start'],posts=post_count,inferred_posts=post_count-len(measured_centers),side_mounts=mounts,held_upper=len(held),
                           original_deck_within_15cm=int(sum(abs(heights)<.15)),edge_within_15cm=int(sum(np.array(distances)<.15))))
        if i in (0,len(rows)-1):
            mid=a+u*(r['start']+r['end'])/2+n*(r['lo']+r['hi'])/2
            side=1
            def at(xy,z):return (np.array([xy[0],deck(xy)+z,xy[1]])-origin).tolist()
            views.append(dict(eye=at(mid+side*n*3-u*2,1.6),target=at(mid,.88)))
    package(base,base,out,files,node_suffix='deck_edge',manifest_key='survey_deck_edges')
    (out/'cameras.json').write_text(json.dumps(views))
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('base','out','rows_file','cache'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--estimated-posts',action='store_true')
    parser.add_argument('--side-mounts',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))
