"""Recover a recessed pedestrian gallery from an open-side path and airborne returns."""
import numpy as np

import trimesh
from shapely.geometry import LineString, Polygon

from returns_fit import extract
from worldblox.export import MAX_TRIANGLES


def rect(origin, basis, s0, s1, t0, t1):
    return Polygon(np.array([[s0,t0],[s1,t0],[s1,t1],[s0,t1]])@basis.T+origin)


def fit(grid, route, polygon, survey, *, points=None, floor_profile=False):
    line=route.centerline
    start=np.asarray(line.coords[0])
    axis=np.asarray(line.coords[-1])-start
    length=np.linalg.norm(axis)
    if length<12 or line.length-length>.02 or not polygon.covers(line):
        return None
    outward=np.array([axis[1],-axis[0]])/length
    side=route.tags.get("colonnade:left")=="open"
    if not side:
        outward=-outward
    basis=np.column_stack((axis/length,outward))
    stations=np.arange(1,length,1.)
    xy=start+stations[:,None]*basis[:,0]
    depths=[polygon.intersection(LineString([p,p+outward*6])).length for p in xy]
    if min(depths)<.7 or max(depths)>4 or np.ptp(depths)>.6:
        return None
    raw=points if points is not None else extract(grid,line.buffer(max(depths)+1),survey.provenance["surface"]["dataset"])
    uv=(raw[:,:2]-start)@basis
    edge=np.median(depths)
    mask=(uv[:,0]>=0)&(uv[:,0]<=length)&(uv[:,1]>edge-1.4)&(uv[:,1]<edge+.5)
    all_uv=uv
    uv=uv[mask]; z=raw[mask,2]
    if len(z)<100:
        return None
    terrain=np.median(survey.ground(*xy.T))
    bins=np.arange(terrain-2,terrain+13,.2)
    histogram,_=np.histogram(z,bins)
    centers=(bins[1:]+bins[:-1])/2
    # Require an observed horizontal landing along most of the facade.
    floor_bin=np.argmax(np.where(abs(centers-terrain)<2.5,histogram,0))
    landing=abs(z-centers[floor_bin])<.15
    if len(np.unique((uv[landing,0]//2).astype(int)))<.65*length/2:
        return None
    floor=float(np.median(z[landing]))
    # The first persistent horizontal return band above door headroom marks
    # the transition from spaced supports to a continuous upper facade.
    ceiling=None
    for h in centers[(centers>floor+2.5)&(centers<floor+9)]:
        take=abs(z-h)<.20
        if len(np.unique((uv[take,0]//2).astype(int)))>.70*length/2:
            ceiling=float(h-.20)
            break
    if ceiling is None:
        return None
    take=(z>floor+.7)&(z<ceiling-.35)
    s=uv[take,0]; t=uv[take,1]; height=z[take]
    order=np.argsort(s)
    clusters=np.split(order,np.where(np.diff(s[order])>1.25)[0]+1)
    piers=[]
    for indices in clusters:
        if len(indices)<5 or np.ptp(height[indices])<1.5:
            continue
        lo,hi=np.quantile(s[indices],[.03,.97])
        if hi-lo>2.4:
            continue
        front=np.median(t[indices])
        # Airborne returns principally observe the exposed face. Depth is inferred.
        piers.append([float(lo-.08),float(hi+.08),float(front-.34),float(front+.08)])
    if len(piers)<3:
        return None
    spacing=np.diff([.5*(a+b) for a,b,_,_ in piers])
    if np.std(spacing)>.30*np.mean(spacing):
        return None
    measured_floor=[]
    if floor_profile:
        for station in np.linspace(0,length,int(np.ceil(length/2))+1):
            # The exposed lip is visible even where the overhead slab hides
            # the path. At either mouth prefer observations on the path axis.
            near=abs(all_uv[:,0]-station)<.95
            near &= abs(raw[:,2]-floor)<.55
            edge_hits=near & (abs(all_uv[:,1]-edge)<.45)
            center_hits=near & (abs(all_uv[:,1])<.42)
            hits=raw[center_hits if center_hits.sum()>=14 else edge_hits,2]
            if len(hits)<12 or np.quantile(hits,.75)-np.quantile(hits,.25)>.12:
                continue
            measured_floor.append([float(station),float(np.median(hits))])
        if (len(measured_floor)<3 or measured_floor[0][0]!=0 or measured_floor[-1][0]!=length
                or np.max(np.diff(np.asarray(measured_floor)[:,0]))>6.):
            measured_floor=[]
    return dict(way=route.id,start=start.tolist(),basis=basis.tolist(),length_m=length,
                edge_m=edge,floor_m=floor,floor_sections=measured_floor,soffit_m=ceiling,piers=piers,
                inner_extent_m=-max(.95,route.geometry.area/line.length/2+.12))


def carve(mesh, profile):
    start=np.array(profile['start']);basis=np.array(profile['basis'])
    # Connect to the ends of the facade where a short continuation remains
    # inside the shell. The mapped approaches continue past both endpoints.
    area=rect(start,basis,-.4,profile['length_m']+.4,profile['inner_extent_m'],profile['edge_m']+1)
    for bounds in profile['piers']:
        area=area.difference(rect(start,basis,*bounds))
    sections=profile.get("floor_sections") or [[0,profile["floor_m"]],[profile["length_m"],profile["floor_m"]]]
    stations,levels=np.array(sections).T
    limits=np.r_[-.4,stations[1:-1],profile["length_m"]+.4]
    cutters=[]
    for lo,hi in zip(limits,limits[1:]):
        strip=area.intersection(rect(start,basis,lo,hi,-10,10))
        for poly in ([strip] if strip.geom_type=="Polygon" else strip.geoms):
            if poly.geom_type!="Polygon" or poly.area<1e-6:
                continue
            solid=trimesh.creation.extrude_polygon(poly,1)
            xy=solid.vertices[:,:2].copy()
            bottom=np.interp((xy-start)@basis[:,0],stations,levels)
            y=np.where(solid.vertices[:,2]>.5,profile["soffit_m"],bottom)
            solid.vertices=np.column_stack((xy[:,0],y,xy[:,1]))
            solid.invert()
            cutters.append(solid)
    out=trimesh.boolean.difference([mesh,*cutters],engine="manifold")
    if not out.is_volume or len(out.faces)>MAX_TRIANGLES:
        raise ValueError("Invalid colonnade subtraction")
    _,dist,idx=mesh.nearest.on_surface(out.triangles_center)
    colors=mesh.visual.face_colors[idx].copy()
    colors[dist>.003]=[147,143,132,255]
    out.visual.face_colors=colors
    return out
