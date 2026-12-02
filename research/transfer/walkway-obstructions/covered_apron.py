"""Rebuild connected, directly observed pavement outside a covered passage portal."""
import json
from pathlib import Path
import sys

import numpy as np
import shapely
import trimesh
from scipy.spatial import Delaunay
from shapely.geometry import Point, box, LineString
from shapely.ops import substring

from covered_route_portals import FLIGHTS,route
from returns_fit import extract
from two_portal_passage import fit
from worldblox.export import linear_colors
from package_measured_approach import package


def build(base,out,record,cache,join=False,reference_profile=None,bridge_gaps=False):
    report=json.loads(record.read_bytes())
    profile=json.loads(reference_profile.read_bytes()) if reference_profile else None
    grid,feature,host=route(report['way'],report['building'])
    manifest=json.loads((base/'manifest.json').read_bytes())
    origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
    cache.mkdir(exist_ok=False,parents=True)
    result=[];files=[]
    centerline=LineString(report['connected_centerline']) if 'connected_centerline' in report else feature.centerline
    width=feature.geometry.area/feature.centerline.length
    for i,line in enumerate(shapely.get_parts(centerline.difference(host))):
        distance=centerline.project(line.interpolate(.5,normalized=True))
        level=np.interp(distance,profile['station_m'],profile['endpoint_m']) if profile else fit(report)['floor_m']
        if line.length<2:continue
        region=line.buffer(10).intersection(grid.polygon)
        p=extract(grid,region,FLIGHTS[0],classes=(0,1,2,6,8))
        near=p[(abs(p[:,2]-level)<.22)&(p[:,3]==p[:,4])]
        cells,ids,counts=np.unique(np.floor(near[:,:2]/.55),axis=0,return_inverse=True,return_counts=True)
        pts=[]
        for group in np.split(near[np.argsort(ids)],np.cumsum(counts)[:-1]):
            if len(group)<3 or np.ptp(group[:,2])>.13:continue
            if np.linalg.eigvalsh(np.cov(group[:,:2].T)).min()<.001:continue
            pts.append(np.median(group[:,:3],axis=0))
        if len(pts)<6:continue
        pts=np.array(pts);tri=Delaunay(pts[:,:2]).simplices
        verts=pts[tri,:2]
        keep=np.max(np.linalg.norm(verts-np.roll(verts,1,axis=1),axis=2),axis=1)<1.9
        measured=shapely.union_all(shapely.polygons(verts[keep]))
        # Extend through small local occlusions on the mapped path only.
        ribbon=line.buffer(feature.geometry.area/feature.centerline.length/2,cap_style='flat',join_style='mitre')
        infill=ribbon.intersection(measured.buffer(1.65))
        if join:
            # Clipping a centerline at an oblique wall can leave the outer lanes
            # unsupported. Clip the full mapped pavement polygon to the wall instead.
            for endpoint in (line.coords[0],line.coords[-1]):
                portal=Point(endpoint)
                if portal.distance(host.boundary)<.02 and measured.distance(portal)<2.5:
                    seam=centerline.buffer(width/2,cap_style="flat").intersection(portal.buffer(2.5))
                    infill=infill.union(seam)
        if bridge_gaps:
            # Complete short gaps on the mapped pavement only when both
            # longitudinal ends reach the already supported walking surface.
            for gap in shapely.get_parts(line.difference(infill)):
                if gap.is_empty or gap.geom_type != 'LineString' or gap.length>3:
                    continue
                a,b=sorted(line.project(Point(xy)) for xy in (gap.coords[0],gap.coords[-1]))
                if a<=.05 or b>=line.length-.05:
                    continue
                section=substring(line,max(0.,a-width/2),min(line.length,b+width/2))
                infill=infill.union(section.buffer(width/2,cap_style='square').intersection(ribbon))
        area=measured.union(infill).difference(host)
        if bridge_gaps:area=shapely.set_precision(area,.001)
        selected=[p for p in shapely.get_parts(area) if p.area>1 and p.intersection(ribbon).area>.25]
        if not selected:continue
        area=shapely.union_all(selected)
        sample=pts[shapely.covers(area.buffer(.05),shapely.points(pts[:,:2]))]
        center=sample[:,:2].mean(axis=0)
        design=np.column_stack((sample[:,:2]-center,np.ones(len(sample))))
        plane=np.linalg.lstsq(design,sample[:,2],rcond=None)[0]
        if np.linalg.norm(plane[:2])>.08:continue
        def top(xy):return (xy-center)@plane[:2]+plane[2]
        # Cross-check only exposed locations inside the proposed outline.
        older=extract(grid,area,FLIGHTS[1],classes=(0,1,2,6,8))
        older=older[(older[:,3]==older[:,4])&(abs(older[:,2]-level)<.40)]
        ground=extract(grid,area,FLIGHTS[1],classes=(2,))
        def score(q):
            errs=abs(top(q[:,:2])-q[:,2]);return dict(n=len(q),mae_m=float(errs.mean()) if len(q) else None,
                                                      within_25cm=int(sum(errs<.25)))
        result.append(dict(approach=i,area_m2=area.area,inferred_path_area_m2=area.difference(measured).area,
                           training_cells=len(sample),slope=plane[:2].tolist(),older_near_level=score(older),older_classified_ground=score(ground)))
        for tile in manifest['tiles']:
            clipped=area.intersection(box(*tile['bounds_east_south_m']))
            for j,part in enumerate(shapely.get_parts(clipped)):
                if part.geom_type!='Polygon' or part.area<.03:continue
                mesh=trimesh.creation.extrude_polygon(part,.14)
                x,s,depth=mesh.vertices.T.copy();xy=np.column_stack((x,s))
                mesh.vertices=np.column_stack((x,top(xy)-.14+depth,s))-origin
                mesh.invert()
                mesh.visual.vertex_colors=linear_colors(np.array([[153,148,142,255]],dtype=np.uint8))[0]
                path=cache/f"{feature.id}-{i}-{tile['id']}-{j}.glb"
                mesh.export(path);files.append(path)
    if not files:raise ValueError('No measured approach connected to the mapped way')
    package(base,base,out,files)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('base','out','record','cache'):p.add_argument(arg,type=Path)
    p.add_argument('--bridge-gaps',action='store_true')
    p.add_argument('--reference-profile',type=Path)
    p.add_argument('--join',action='store_true')
    print(json.dumps(build(**vars(p.parse_args())),indent=2))
