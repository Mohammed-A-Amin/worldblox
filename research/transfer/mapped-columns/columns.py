"""Reconstruct rectangular stone columns from repeated horizontal LiDAR sections."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
import trimesh

from returns_fit import extract


def outlines(grid, responses):
    objects = {}
    for url, digest in responses.items():
        filename = sha256(url.encode()).hexdigest()[:24]+".json"
        raw = (Path(".cache/osm")/filename).read_bytes()
        if sha256(raw).hexdigest()!=digest:
            raise ValueError(url)
        objects.update({(o["type"],o["id"]):o for o in json.loads(raw)["elements"]})
    for (kind, fid), way in objects.items():
        tags=way.get("tags",{})
        if kind!="way" or tags.get("man_made")!="column" or tags.get("material")!="stone":
            continue
        ids=way["nodes"]
        if len(ids)<4 or ids[0]!=ids[-1] or tags.get("indoor","no")!="no":
            continue
        polygon=Polygon([grid.project(objects["node",i]["lon"],objects["node",i]["lat"]) for i in ids])
        if polygon.is_valid and grid.polygon.covers(polygon) and 1<=polygon.area<=100:
            yield fid,polygon


def rectangular_section(uv):
    lo,hi=np.quantile(uv,[.015,.985],axis=0)
    if np.any(hi-lo<.25):
        return None
    # Require returns near all four sides away from their corners.
    mid=(lo+hi)/2
    for axis in (0,1):
        cross=1-axis
        central=abs(uv[:,cross]-mid[cross])<.38*(hi[cross]-lo[cross])
        for bound in (lo[axis],hi[axis]):
            if np.sum(central & (abs(uv[:,axis]-bound)<.12))<2:
                return None
    return [lo[0],lo[1],hi[0],hi[1]]


def masonry_profile(rings, uv, elevation, ground, top):
    height = top - ground
    shaft = np.array([r[1:] for r in rings if .18 < (r[0]-ground)/height < .66])
    if len(shaft) < 4 or np.max(np.ptp(shaft, axis=0)) > .18:
        return rings
    straight = np.median(shaft,axis=0)
    upper = elevation > top-.75
    counts, bins = np.histogram(elevation[upper], bins=np.arange(top-.75,top+.10,.05))
    cap_level = bins[np.argmax(counts)] + .025
    lower = abs(elevation-cap_level)<.09
    higher = elevation>cap_level+.14
    if lower.sum()<24 or higher.sum()<24:
        return rings
    cap = rectangular_section(uv[lower])
    crest = rectangular_section(uv[higher])
    if cap is None or crest is None:
        return rings
    lo,hi=np.array(cap[:2]),np.array(cap[2:])
    for r in (straight,crest):
        if np.any(lo>=r[:2]) or np.any(hi<=r[2:]):
            return rings
    # Above the last shaft observations, cap thickness and bevel are inferred.
    # Do not extend a hypothesized taper through the unobserved interval.
    return [[ground+.1,*straight],[cap_level-.20,*straight],
            [cap_level-.15,*cap],[cap_level,*cap],
            [cap_level,*crest],[top,*crest]]


def fit(polygon, points, ground, *, masonry=False):
    if len(points)<100 or polygon.area/polygon.minimum_rotated_rectangle.area<.90:
        return None
    center=np.asarray(polygon.centroid.coords[0])
    vector=np.diff(np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:2],axis=0)[0]
    axis=vector/np.linalg.norm(vector)
    basis=np.column_stack((axis,[-axis[1],axis[0]]))
    uv=(points[:,:2]-center)@basis
    elevation=points[:,2]
    top=np.quantile(elevation,.995)
    if not 2<top-ground<25:
        return None
    cuts=np.linspace(ground+.4,top,int(np.ceil((top-ground-.4)/.30))+1)
    rings=[]
    for lower,upper in zip(cuts,cuts[1:]):
        selected=uv[(elevation>=lower)&(elevation<upper)]
        if len(selected)<12:
            continue
        rect=rectangular_section(selected)
        if rect is None:
            middle=(lower+upper)/2
            rect=rectangular_section(uv[abs(elevation-middle)<.75]) if middle>ground+.8 else None
        if rect:
            rings.append([(lower+upper)/2,*rect])
    if len(rings)<len(cuts)*.5 or rings[0][0]>ground+1.2 or rings[-1][0]<top-.55:
        return None
    # Keep the last observed shaft section across the unobserved ground contact.
    if masonry:
        rings=masonry_profile(rings,uv,elevation,ground,top)
    if rings[-1][0] < top:
        rings.append([top,*rings[-1][1:]])
    rings=np.array([[ground-.20,*rings[0][1:]],*rings])
    vertices=[]
    for y,x0,z0,x1,z1 in rings:
        xy=np.array([[x0,z0],[x1,z0],[x1,z1],[x0,z1]])@basis.T+center
        vertices.extend(np.column_stack((xy[:,0],np.full(4,y),xy[:,1])))
    faces=[[0,1,2],[0,2,3]]
    for i in range(len(rings)-1):
        for a in range(4):
            b=(a+1)%4
            faces.extend([[4*i+a,4*i+a+4,4*i+b],[4*i+b,4*i+a+4,4*i+b+4]])
    k=4*(len(rings)-1)
    faces.extend([[k,k+2,k+1],[k,k+3,k+2]])
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    if mesh.volume<0:
        mesh.invert()
    if not mesh.is_volume or mesh.area_faces.min() <= 1e-9:
        raise ValueError("Invalid column solid")
    mesh.visual.vertex_colors=[154,148,137,255]
    return mesh,dict(rings=rings.tolist(),center=center.tolist(),basis=basis.tolist(),returns=len(points))


def builder(grid, responses, survey, original, *, masonry=False):
    source=survey.provenance["surface"]["dataset"]
    models=[]
    records=[]
    for fid,poly in outlines(grid,responses):
        raw=extract(grid,poly.buffer(.2),source)
        result=fit(poly,raw,float(survey.ground(*poly.centroid.coords[0])),masonry=masonry)
        if result:
            mesh,report=result
            models.append((fid,poly,mesh))
            records.append(dict(way=fid,**report))
    survey.provenance["mapped_stone_columns"]=dict(dataset=source,masonry=masonry,profiles=records)
    def emit(scenery,tile,terrain_survey,heights):
        items=original(scenery,tile,terrain_survey,heights)
        for fid,poly,mesh in models:
            if tile.covers(Polygon(mesh.vertices[:,[0,2]]).convex_hull):
                items.append(("stone_column",mesh.copy()))
        return items
    return emit
