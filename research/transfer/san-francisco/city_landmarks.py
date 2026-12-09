"""San Francisco's two western suspension crossings in city-local metres (east, up, south)."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon, shape

from city_evidence import FRAME


LANDMARK_AREA_IDS = frozenset({"w1560010161", "w1560010166", "r21407754", "w1011568818"})
BAY_TOWERS = [(-122.38582312, 37.79075314), (-122.38064765, 37.79558805),
              (-122.37507965, 37.80078740), (-122.36989976, 37.80562229)]
GATE_TOWERS = [(-122.47789123, 37.81401449), (-122.47923353, 37.82550269)]


class Bridge:
    def __init__(self, name, lonlat, footprint):
        self.name = name
        points = np.array([FRAME.project(*p) for p in lonlat])
        self.start = points[0]
        delta = points[-1] - self.start
        self.along = delta / np.linalg.norm(delta)
        self.across = np.array([-self.along[1], self.along[0]])
        self.towers = (points - self.start) @ self.along
        self.footprint = footprint
        stations = (shapely.get_coordinates(footprint) - self.start) @ self.along
        self.begin, self.end = stations.min(), stations.max()
        self.gate = name == "golden-gate"
        self.role = "bridge_red" if self.gate else "bridge_gray"
        self.half = 13.7 if self.gate else 14.3
        self.top = 227.0 if self.gate else 160.0
        if self.gate:
            self.height_stations = [self.begin, -343, 0, self.towers[-1]/2, self.towers[-1]]
            self.road_levels = [55.35, 69.0, 75.0, 82.57, 75.0]
        else:
            t0,t1,t2,t3=self.towers
            self.height_stations = [self.begin,t0-354,t0,(t0+t1)/2,t1,(t1+t2)/2,t2,(t2+t3)/2,t3,t3+354,self.end]
            self.road_levels = [55,65,71,74,72,72,72,74,71,65,62]

    def height(self, x, z):
        s = (x-self.start[0])*self.along[0] + (z-self.start[1])*self.along[1]
        return np.interp(s, self.height_stations, self.road_levels)

    def pos(self, s, off, y):
        x,z = self.start + self.along*s + self.across*off
        return np.array([x,y,z])

    def strip(self, low, high):
        coords = [self.pos(s,offset,0)[[0,2]] for s,offset in ((low,-150),(high,-150),(high,150),(low,150))]
        return self.footprint.intersection(Polygon(coords))


@lru_cache(maxsize=1)
def _bridges():
    data = json.loads(Path(__file__).with_name("bridge-decks.geojson").read_text())
    footprints = {}
    for feature in data["features"]:
        poly = shapely.transform(shape(feature["geometry"]), FRAME.project, interleaved=False)
        footprints.setdefault(feature["properties"]["bridge"], []).append(poly)
    return (Bridge("golden-gate", GATE_TOWERS, shapely.union_all(footprints["golden-gate"])),
            Bridge("bay-west", BAY_TOWERS, shapely.union_all(footprints["bay-west"])))


def bridge_corridors():
    """Deck footprints, clipped to the county by the source index, in city-local X/Z."""
    return {b.name:b.footprint for b in _bridges()}


def bridge_deck_height(x, z, *, lower=False):
    """Absolute meters. Scalar out-of-coverage is None; array out-of-coverage is NaN."""
    x,z = np.broadcast_arrays(np.asarray(x,dtype=float), np.asarray(z,dtype=float))
    out = np.full(x.shape, np.nan)
    for b in _bridges():
        mask = shapely.intersects_xy(b.footprint,x,z)
        if np.any(mask):
            out[mask] = b.height(x[mask],z[mask]) - (10.7 if lower and not b.gate else 0)
    if out.ndim == 0:
        return float(out) if np.isfinite(out) else None
    return out


def rod(a, b, radius):
    return trimesh.creation.cylinder(radius=radius, sections=6, segment=np.array([a,b]))


def slab(poly, bridge, drop):
    # Extrude in the map plane, then warp both surfaces to the local deck grade.
    mesh = trimesh.creation.extrude_polygon(shapely.set_precision(poly, .0001), height=.6, engine="earcut")
    x,z,thickness = mesh.vertices.T.copy()
    mesh.vertices = np.column_stack((x,bridge.height(x,z) - drop - .6 + thickness,z))
    mesh.faces = mesh.faces[:,::-1]
    return mesh


def block(b, station, off, low, high, length, width):
    transform = np.eye(4)
    transform[:3,0] = [b.along[0],0,b.along[1]]
    transform[:3,2] = [b.across[0],0,b.across[1]]
    transform[:3,3] = b.pos(station,off,(low+high)/2)
    return trimesh.creation.box([length,high-low,width], transform=transform)


def deck_sections(b):
    for i, a in enumerate(np.arange(b.begin, b.end, 30.0)):
        end = min(b.end, a+30.)
        parts = [p for p in shapely.get_parts(b.strip(a-.000001, end)) if p.geom_type == "Polygon" and p.area > .02]
        if not parts:
            continue
        drops = (0.0,) if b.gate else (0.0,10.7)
        for drop in drops:
            yield f"{b.name}-deck-{i}-{drop:g}", trimesh.util.concatenate([slab(p,b,drop) for p in parts]), "asphalt"


def tower(b, s, index):
    # The north Golden Gate tower center falls just beyond the county cut.
    # Its mapped in-county base is kept by the city's ordinary generator.
    if s > b.end:
        return
    land = b.pos(s,0,0)
    road = b.height(land[0],land[2])
    shapes=[]
    for sign in (-1,1):
        for lo,hi,length,width in ((4,road,15,9),(road,b.top*.74,11,7),(b.top*.74,b.top,8,5)):
            shapes.append(block(b,s,sign*b.half,lo,hi,length,width))
    if b.gate:
        for hi in (26,52,121,161,193,223):
            shapes.append(block(b,s,0,hi-4,hi,6,2*b.half))
    else:
        for lo,hi in ((8,road-13),(road+8,115),(115,152)):
            for sign in (-1,1):
                shapes.append(rod(b.pos(s,sign*b.half,lo),b.pos(s,-sign*b.half,hi),1))
        shapes.append(block(b,s,0,b.top-3,b.top,5,2*b.half))
    yield f"{b.name}-tower-{index}", trimesh.util.concatenate(shapes), b.role
    yield f"{b.name}-pier-{index}", block(b,s,0,0,7,20,2*b.half+8), "stone"


def suspension_span(b, index, left, right, left_y, right_y, sag):
    stop = min(right,b.end-3)
    if stop <= left:
        return
    intervals = max(1,round((right-left)/15.24))
    stations = np.linspace(left,right,intervals+1)
    stations = np.r_[stations[stations < stop], stop]
    t=(stations-left)/(right-left)
    cable=left_y*(1-t)+right_y*t - 4*sag*t*(1-t)
    road=np.interp(stations,b.height_stations,b.road_levels)
    for k in range(0,len(stations)-1,6):
        shapes=[]
        for j in range(k,min(k+6,len(stations)-1)):
            s0,s1=stations[j:j+2]
            shapes.append(rod(b.pos(s0,-b.half,road[j]-.7),b.pos(s0,b.half,road[j]-.7),.35))
            for side in (-b.half,b.half):
                shapes.append(rod(b.pos(s0,side,cable[j]),b.pos(s1,side,cable[j+1]),.46 if b.gate else .37))
                if j and cable[j] > road[j]+1:
                    shapes.append(rod(b.pos(s0,side,road[j]),b.pos(s0,side,cable[j]),.09))
                bottom = 9.0 if b.gate else 10.7
                # Two horizontal rails and a diagonal per panel give the deck truss its profile.
                for dy in (-bottom,0):
                    shapes.append(rod(b.pos(s0,side,road[j]+dy),b.pos(s1,side,road[j+1]+dy),.28))
                a,bend = (0,-bottom) if j%2 else (-bottom,0)
                shapes.append(rod(b.pos(s0,side,road[j]+a),b.pos(s1,side,road[j+1]+bend),.25))
        yield f"{b.name}-cables-{index}-{k}",trimesh.util.concatenate(shapes),b.role


def landmark_shapes():
    """Yield (landmark component identifier, absolute metric mesh, shared palette role)."""
    for b in _bridges():
        yield from deck_sections(b)
        for i,s in enumerate(b.towers):
            yield from tower(b,s,i)
        if b.gate:
            t0,t1 = b.towers
            spans = [(-343,t0,73,b.top,26),(t0,t1,b.top,b.top,137)]
        else:
            t0,t1,t2,t3 = b.towers
            anchor=(t1+t2)/2
            yield "bay-west-center-anchorage",block(b,anchor,0,0,67,69,39),"stone"
            spans=[(t0-354,t0,65,b.top,17),(t0,t1,b.top,b.top,81),
                   (t1,anchor,b.top,67,17),(anchor,t2,67,b.top,17),
                   (t2,t3,b.top,b.top,81),(t3,t3+354,b.top,65,17)]
        for i,span in enumerate(spans):
            yield from suspension_span(b,i,*span)
    yield from _pyramid()
    yield from _coit()


LANDMARK_BUILDING_IDS = frozenset({
    "w24222973", "w136615987", "w451336893", "w451336895", "w451336898", "w451336901",
    "w451336902", "w1568330382", "w1568330383", "w1568330384", "w1568330385",
    "w28824850", "w451331530", "w451331532", "w451331533", "w451331534", "w451331535", "r19887389",
})


@lru_cache(maxsize=1)
def _footprints():
    data=json.loads(Path(__file__).with_name("landmark-footprints.geojson").read_text())
    return {f["id"]:shapely.transform(shape(f["geometry"]),FRAME.project,interleaved=False) for f in data["features"]}


def _solid(poly, base, top):
    mesh=trimesh.creation.extrude_polygon(poly,height=top-base,engine="earcut")
    x,z,y=mesh.vertices.T.copy()
    mesh.vertices=np.column_stack((x,base+y,z))
    mesh.faces=mesh.faces[:,::-1]
    return mesh


def _joined_rings(bottom, top):
    """Solid with a quad strip between corresponding convex rings."""
    n=len(bottom)
    faces=[]
    for i in range(n):
        j=(i+1)%n
        faces.extend([(i,j,j+n),(i,j+n,i+n)])
    for i in range(1,n-1):
        faces.extend([(0,i+1,i),(n,n+i,n+i+1)])
    mesh=trimesh.Trimesh(np.vstack((bottom,top)),faces,process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _pyramid():
    footprint=_footprints()["w24222973"].minimum_rotated_rectangle
    corners=np.asarray(footprint.exterior.coords)[:4]
    center=corners.mean(axis=0)
    directions=corners-center
    directions /= np.linalg.norm(directions,axis=1)[:,None]/np.sqrt(2)
    ground=5.404
    def ring(level, half_width):
        c=center + directions*half_width
        return np.column_stack((c[:,0],np.full(4,ground+level),c[:,1]))
    yield "transamerica-lobby",_joined_rings(ring(0,17),ring(18,17)),"glass"
    truss=[]
    foot=ring(0,26.52)
    deck=ring(18,22.1)
    for i in range(4):
        j=(i+1)%4
        for n in range(4):
            a=n/4
            b=(n+1)/4
            mid=(a+b)/2
            support=foot[i]*(1-mid)+foot[j]*mid
            truss.extend([rod(support,deck[i]*(1-t)+deck[j]*t,.75) for t in (a,b)])
    yield "transamerica-base-columns",trimesh.util.concatenate(truss),"stone"
    yield "transamerica-offices",_joined_rings(ring(18,22.1),ring(198,6.1)),"stone"
    yield "transamerica-spire",_joined_rings(ring(198,6.1),ring(260,.12)),"stone"
    yield "transamerica-core-wings",_solid(_footprints()["w136615987"],ground+145,ground+215),"stone"
    glazing=[]
    for floor in range(44):
        low=18+(floor+.24)*180/44
        high=18+(floor+.68)*180/44
        lower=ring(low,np.interp(low,[18,198],[22.1,6.1]))
        upper=ring(high,np.interp(high,[18,198],[22.1,6.1]))
        for i in range(4):
            j=(i+1)%4
            count=max(2,round(np.linalg.norm(lower[j]-lower[i])/2.1))
            for col in range(count):
                a,b=(col+.14)/count,(col+.86)/count
                panel=np.array([lower[i]*(1-a)+lower[j]*a,lower[i]*(1-b)+lower[j]*b,
                                upper[i]*(1-b)+upper[j]*b,upper[i]*(1-a)+upper[j]*a])
                normal=(directions[i]+directions[j])/2
                shift=np.array([normal[0],0,normal[1]])
                glazing.append(_joined_rings(panel+shift*.015,panel+shift*.07))
    yield "transamerica-window-rows",trimesh.util.concatenate(glazing),"glass"


def _coit():
    footprints=_footprints()
    ground=91.76
    parts=[("w451331532",0,5),("w451331533",5,10),("w451331535",5,8),("w451331534",5,12),
           ("w451331530",12,50),("r19887389",50,53),("r19887389",61.5,64)]
    for fid,bottom,top in parts:
        yield f"coit-{fid}-{top:g}",_solid(footprints[fid],ground+bottom,ground+top),"stone"
    center=footprints["r19887389"].centroid
    crown=[]
    for angle in np.arange(8)*np.pi/4:
        # Faceted jambs suggest the open observation arcade at the crown.
        axis=np.array([np.cos(angle),np.sin(angle)])
        x,z=np.array([center.x,center.y])+4.1*axis
        crown.append(rod(np.array([x,ground+53,z]),np.array([x,ground+61.5,z]),.56))
    yield "coit-observation-arcade",trimesh.util.concatenate(crown),"stone"
