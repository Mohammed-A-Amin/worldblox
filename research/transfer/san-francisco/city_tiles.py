"""Compile one 256 m geographic cell into native colored surfaces and fitted facade bays."""

import base64
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct
import sys

import mapbox_earcut
import numpy as np
import shapely
from shapely import box, Point, STRtree
from shapely.geometry import shape

from city_street_detail import door, prop
from city_evidence import Elevation, FRAME, ROOT, TILE
from worldblox.architectural_facade import COLORS
from worldblox.architectural_materials import authored_roof_role
from worldblox.buildings import _meters
from worldblox.grid import METERS_PER_STUD as SCALE
from worldblox.roof_composition import SUPPORTED_SHAPES, partition_planes, roof_profile
from worldblox.mapdata import ROAD_WIDTH, _measure, _polygons

sys.path.insert(0,str(ROOT/"research/berkeley/accuracy-pilot"))
from campus_catalog import classify, FAMILIES
from city_profile import load_city_profile

PALETTE = {**{k: tuple(v[:3]) for k,v in COLORS.items()},
           "urban":(155,149,134), "green":(112,145,91), "forest":(74,112,76),
           "sand":(202,187,153),"sea":(81,133,155),"asphalt":(83,85,86),
           "walk":(187,178,161),"rail":(106,95,86),"tree":(79,123,76),
           "stripe":(220,212,177),"bridge_red":(183,71,43),"bridge_gray":(132,142,145)}
COLOR = {k:i for i,k in enumerate(PALETTE)}
FACADE = {"residential_bays":1,"street_retail":2,"modern_grid":3,"concrete_fins":3,
          "classical_masonry":4,"arched_masonry":4,"brick_residential":4}
STEP = 16
UNIT_SQUARE = np.array([[0,0],[1,0],[1,1],[0,1]],float)
UP_QUAD = np.array([[0,2,1],[0,3,2]])
WALK = {"path","footway","steps","pedestrian","cycleway","bridleway"}
ROAD_SKIP = {"construction","proposed","abandoned","platform","bus_stop","elevator","corridor"}
_CACHE = {}


def project(g):
    return shapely.transform(g, FRAME.project, interleaved=False)


def query(db, table, columns, bounds):
    w,s,e,n = bounds
    return db.execute(f"SELECT {columns} FROM spatial s JOIN {table} t ON t.rowid=s.id "
                      "WHERE s.minx<=? AND s.maxx>=? AND s.miny<=? AND s.maxy>=? ORDER BY t.rowid",
                      (e,w,n,s))


def lonlat_bounds(rect):
    x0,z0,x1,z1 = rect.bounds
    w,n=FRAME.lonlat(x0,z0)
    e,s=FRAME.lonlat(x1,z1)
    return float(w),float(s),float(e),float(n)


def b64(a):
    return base64.b64encode(a).decode("ascii")


def polys(g):
    return _polygons(g)


def lines(g):
    if g.is_empty:
        return
    if g.geom_type in {"LineString","LinearRing"}:
        yield g
    elif hasattr(g,"geoms"):
        for piece in g.geoms:
            yield from lines(piece)


class Meshes:
    def __init__(self, origin):
        self.origin = np.array([origin[0],0,origin[1]])
        self.parts = defaultdict(list)

    def add(self, kind, vertices, faces, material):
        if len(faces):
            faces=np.asarray(faces,dtype=np.int32).reshape(-1,3)
            colors=np.broadcast_to(COLOR[material] if isinstance(material,str) else material,(len(faces),))
            self.parts[kind].append((np.asarray(vertices), faces, colors))

    def pack(self):
        packed=[]
        for kind,parts in self.parts.items():
            vs=[]; fs=[]; cs=[]; nv=0
            for v,f,c in parts:
                vs.append(v); fs.append(f+nv); cs.append(c); nv+=len(v)
            v=np.rint((np.concatenate(vs)-self.origin)*10).astype(np.int32)
            if v.min() < -32768 or v.max() > 32767:
                raise ValueError(f"coordinate out of range for {kind}: {v.min()}..{v.max()}")
            f=np.concatenate(fs); c=np.concatenate(cs).astype("u1")
            for start in range(0,len(f),8000):
                tris=v[f[start:start+8000]]
                normal=np.cross((tris[:,1]-tris[:,0]).astype('int64'),tris[:,2]-tris[:,0])
                keep=np.any(normal!=0,axis=1)
                if kind=="ground":
                    keep=normal[:,1]!=0
                    flipped=normal[:,1]<0
                    tris[flipped]=tris[flipped][:,[0,2,1]]
                if not keep.any():
                    continue
                pos,idx=np.unique(tris[keep].reshape(-1,3),axis=0,return_inverse=True)
                packed.append(dict(kind=kind,v=b64(pos.astype("<i2").tobytes()),
                                   f=b64(idx.astype("<u2").tobytes()),c=b64(c[start:start+8000][keep].tobytes())))
        return packed


def xyz(xz,y):
    xz=np.asarray(xz)
    return np.column_stack((xz[:,0], np.broadcast_to(y,len(xz)), xz[:,1]))


def triangulate(poly):
    rings=[np.asarray(r.coords)[:-1,:2] for r in (poly.exterior,*poly.interiors)]
    p=np.vstack(rings)
    f=mapbox_earcut.triangulate_float64(p,np.cumsum([len(r) for r in rings],dtype=np.uint32)).reshape(-1,3)
    # Earcut emits positive 2D signed area even for clockwise source rings. Z runs south.
    return p,f[:,::-1]


class Ground:
    def __init__(self,dem,x,z):
        self.dem=dem
        self.x,self.z=x-2*TILE,z-2*TILE
        coords=np.arange(0,5*TILE+STEP,STEP)
        xx,zz=np.meshgrid(self.x+coords,self.z+coords)
        self.val=dem.sample(xx,zz)

    def at(self,p):
        p=np.atleast_2d(p)
        gx=(p[:,0]-self.x)/STEP; gz=(p[:,1]-self.z)/STEP
        nx, nz=self.val.shape[1]-1,self.val.shape[0]-1
        a=np.clip(np.floor(gx).astype(int),0,nx-1); b=np.clip(np.floor(gz).astype(int),0,nz-1)
        dx,dz=gx-a,gz-b
        left=self.val[b,a]; right=self.val[b+1,a+1]
        height=left+(right-left)*np.minimum(dx,dz)+(self.val[b,a+1]-left)*np.maximum(dx-dz,0)+(self.val[b+1,a]-left)*np.maximum(dz-dx,0)
        outside=(gx<0)|(gz<0)|(gx>nx)|(gz>nz)
        if outside.any():
            height[outside]=self.dem.sample(*p[outside].T)
        return height


def area_role(tags):
    land=tags.get("landuse") or tags.get("natural") or tags.get("leisure")
    if land in {"wood","forest","scrub"}: return "forest"
    if land in {"park","garden","meadow","grass","heath","grassland","recreation_ground","golf_course","pitch","cemetery","village_green","playground","allotments","nature_reserve"}: return "green"
    if land in {"beach","sand","bare_rock"}: return "sand"
    if land in {"water","wetland","swimming_pool"} or tags.get("water"): return "sea"
    if tags.get("amenity")=="parking": return "asphalt"
    if tags.get("place")=="square" or tags.get("area:highway") in {"footway","pedestrian"}: return "walk"
    return None


def terrain(mesh, overview, land, rect, ground, areas):
    if land.is_empty: return
    x,z=rect.bounds[:2]
    # Use the same globally aligned grid and diagonal on both sides of every tile edge.
    for step,batch in ((STEP,mesh),(64,overview)):
        xx,zz=np.meshgrid(x+np.arange(0,TILE,step), z+np.arange(0,TILE,step))
        cells=np.column_stack((xx.ravel(),zz.ravel()))
        squares=shapely.box(cells[:,0],cells[:,1],cells[:,0]+step,cells[:,1]+step)
        inside=shapely.covers(land,squares)
        active=shapely.intersects(land,squares)
        colors=np.full(len(cells),COLOR["urban"],dtype=np.uint8)
        for role,poly in areas:
            colors[shapely.intersects_xy(poly,*(cells+step/2).T)] = COLOR[role]
        if inside.any():
            pts=(cells[inside,None,:]+UNIT_SQUARE*step).reshape(-1,2)
            faces=(UP_QUAD+4*np.arange(inside.sum())[:,None,None]).reshape(-1,3)
            batch.add("ground",xyz(pts,ground.at(pts)),faces,np.repeat(colors[inside],2))
        for i in np.flatnonzero(active & ~inside):
            for poly in polys(land.intersection(squares[i])):
                pts,faces=triangulate(poly)
                batch.add("ground",xyz(pts,ground.at(pts)),faces,int(colors[i]))


def subdivide(line, step):
    p=np.asarray(line.coords)[:,:2]
    if len(p)<2: return p
    lengths=np.linalg.norm(np.diff(p,axis=0),axis=1)
    keep=np.r_[True,lengths>1e-5]
    p=p[keep]
    if len(p)<2:return p
    return np.vstack([*(a+(b-a)*np.arange(n)[:,None]/n for a,b,n in zip(p,p[1:],np.ceil(np.linalg.norm(np.diff(p,axis=0),axis=1)/step).astype(int))),p[-1]])


def ribbon(batch,p,height,width,role,kind="roads"):
    if len(p)<2: return
    v=np.diff(p,axis=0)
    v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6)
    n=np.column_stack((-v[:,1],v[:,0]))
    sums=np.vstack([n[0],n[1:]+n[:-1],n[-1]])
    denom=np.maximum(.35,np.abs((sums*np.vstack((n,n[-1]))).sum(axis=1)))
    side=sums/denom[:,None]*width/2
    v=np.stack((p-side,p+side),axis=1).reshape(-1,2)
    faces=(np.array([[0,1,2],[1,3,2]])+np.arange(len(p)-1)[:,None,None]*2).reshape(-1,3)
    batch.add(kind,xyz(v,height(v)),faces,role)


def draw_road(mesh,overview,geom,tags,kind,ground,rect,deck=None):
    road=tags.get("highway","")
    if road in ROAD_SKIP or tags.get("tunnel","no") not in {"no","false"} or tags.get("location")=="underground": return
    if kind=="rail" and tags.get("railway")=="subway": return
    width=_measure(tags.get("width"),_measure(tags.get("lanes"),0)*3.1 or ROAD_WIDTH.get(road,3.2))
    width=min(width,48.)
    bridge=tags.get("bridge","no") not in {"no","false"}
    role="rail" if kind=="rail" else ("sea" if kind=="waterway" else ("walk" if road in WALK else "asphalt"))
    layer=float(_meters(tags.get("layer")) or 0)
    lift=.18 if road in WALK else .28
    if kind=="rail":lift=.42
    for seg in lines(geom.intersection(rect)):
        p=subdivide(seg,8)
        if len(p)<2:continue
        lower=tags.get("destination:ref")=="I 80 East" or ("east" in tags.get("name","").lower()) or tags.get("layer")=="2"
        deck_y=None if deck is None or not bridge else np.asarray(deck(p[:,0],p[:,1],lower=lower),dtype=float)
        if deck_y is not None and np.isfinite(deck_y).all():
            continue
        if deck_y is not None and np.isfinite(deck_y).any():
            # The landmark owns the measured road deck through its corridor.
            level=lambda v:np.where(np.isfinite(h:=deck(v[:,0],v[:,1],lower=lower)),h+.08,np.maximum(0,ground.at(v))+max(1.2,layer*4)+lift)
        elif bridge:
            level=lambda v:np.maximum(0,ground.at(v))+max(1.2,layer*4)+lift
        else:
            level=lambda v:ground.at(v)+lift
        ribbon(mesh,p,level,width,role)
        if road in {"motorway","trunk","primary","secondary"}:
            ribbon(overview,subdivide(seg,48),level,width,role)
        if road not in WALK and tags.get("sidewalk") in {"both","left","right"}:
            d=np.gradient(p,axis=0); d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-6)
            normal=np.column_stack((-d[:,1],d[:,0]))
            for sign,name in ((1,"right"),(-1,"left")):
                if tags["sidewalk"] in {"both",name}:
                    ribbon(mesh,p+normal*sign*(width/2+.85),lambda v:level(v)+.10,1.7,"walk")
    return True


def matched_height(poly,tree,values):
    candidates=tree.query(poly,predicate="intersects")
    if len(candidates)==0:return None
    g=tree.geometries[candidates]
    overlap=shapely.area(shapely.intersection(g,poly))
    scores=overlap/(poly.area+shapely.area(g)-overlap)
    j=int(np.argmax(scores))
    return values[candidates[j]] if scores[j]>=.5 else None


def shell(mesh,overview,walls,poly,rect,tags,style,height,low,ground,nearby,roads,counts):
    footprint=shapely.orient_polygons(poly)
    clipped=footprint if rect.covers(footprint) else footprint.intersection(rect)
    if clipped.is_empty:return
    present=list(polys(clipped))
    if not present:return
    seed=style["seed"]; family=style["family"]; wall=style["wall"]
    x,z=poly.representative_point().coords[0]
    base=max(0.,ground.at([[x,z]])[0])
    exterior=np.asarray(footprint.exterior.coords)[:,:2]
    # A single level eave and a downhill foundation are shared across district boundaries.
    top=base+height
    shape=tags.get("roof:shape","")
    pitched=shape in SUPPORTED_SHAPES-{"flat"}
    roof=authored_roof_role(tags,family,pitched,seed)
    roof_faces=[]; eave=top
    if pitched:
        _,_,eave,gradients,offsets=roof_profile(footprint,tags,family,np.empty((0,2)),np.empty(0),top)
        # Keep the sloped gable ends attached to the same ridge and hips as the roof.
        for region,grad,offset in partition_planes(footprint,gradients,offsets):
            piece=region.intersection(clipped)
            for patch in polys(piece):
                pts,f=triangulate(patch)
                roof_faces.append((xyz(pts,eave+pts@grad+offset),f))
            for edge in lines(region.boundary.intersection(footprint.boundary).intersection(rect)):
                p=np.asarray(edge.coords)[:,:2]
                y=eave+p@grad+offset
                if np.max(y)-eave<.08:continue
                v=np.stack((xyz(p,eave),xyz(p,y)),axis=1).reshape(-1,3)
                f=(np.array([[0,1,2],[1,3,2]])+np.arange(len(p)-1)[:,None,None]*2).reshape(-1,3)
                mesh.add("buildings",v,f,wall)
    if not roof_faces:
        roof_faces=[(xyz(p,top),f) for q in present for p,f in [triangulate(q)]]
    large=height>24 or poly.area>950
    for v,f in roof_faces:
        mesh.add("buildings",v,f,roof)
        if large: overview.add("buildings",v,f,roof)
    for ring in (footprint.exterior,*footprint.interiors):
        points=np.asarray(ring.coords)[:,:2]
        for segment in lines(shapely.LineString(points).intersection(rect)) if not rect.covers(footprint) else [ring]:
            p=np.asarray(segment.coords)[:,:2]
            if len(p)<2:continue
            feet=ground.at(p)-.25 if low<=0 else np.full(len(p),base+low)
            feet=np.minimum(feet,eave-.1)
            v=np.stack([xyz(p,feet),xyz(p,eave)],axis=1).reshape(-1,3)
            f=(np.array([[0,1,2],[1,3,2]])+2*np.arange(len(p)-1)[:,None,None]).reshape(-1,3)
            mesh.add("buildings",v,f,wall)
            if large: overview.add("buildings",v,f,wall)
            diff=np.diff(p,axis=0); lengths=np.linalg.norm(diff,axis=1)
            floor=max(1,min(100,round((eave-base-low)/FAMILIES[family].floor_m)))
            for j in np.flatnonzero(lengths>2.8):
                a,b=p[j],p[j+1]; length=lengths[j]
                n=diff[j][::-1]*[1,-1]/length
                mid=(a+b)/2
                probe=Point(*(mid+.55*n))
                if len(nearby.query(probe,predicate="within")):continue
                if family=="service" and length<6:continue
                pitch=FAMILIES[family].pitch_m*style["pitch"]
                bays=max(1,min(140,round(length/pitch)))
                # Walk-distance openings are inferred. Put shop glazing only on street-facing walls.
                facade=FACADE.get(family,0)
                if facade==2 and len(roads.geometries) and roads.geometries[roads.nearest(probe)].distance(probe)>18:
                    facade=0
                bottom=max(base+low,float((feet[j]+feet[j+1])/2)) if low<=0 else base+low
                if eave-bottom<2.4:continue
                coords=tuple(round(t*10) for t in (*(a-np.array(rect.bounds[:2])),*(b-np.array(rect.bounds[:2])),bottom,eave))
                walls.extend(struct.pack("<6h4B",*coords,floor,bays,facade,COLOR[wall]))


def plants(mesh,points,ground):
    if not points:return
    xy=np.array([p for p,h in points])
    h=np.array([h for p,h in points])
    y=ground.at(xy)
    for i in range(len(xy)):
        c=xy[i]; height=h[i]; radius=min(4.,height*.29)
        ring=np.array([[1,0],[.5,.866],[-.5,.866],[-1,0],[-.5,-.866],[.5,-.866]])
        p=np.vstack([xyz([c],y[i]+height),xyz(c+ring*radius,y[i]+.63*height),xyz([c],y[i]+.27*height)])
        k=np.arange(6); faces=np.vstack([np.column_stack([k*0,k+1,(k+1)%6+1]),np.column_stack([k*0+7,(k+1)%6+1,k+1])])
        mesh.add("trees",p,faces,"tree")
        trunk=np.vstack([xyz(c+ring[::2]*.25,y[i]),xyz(c+ring[::2]*.20,y[i]+height*.45)])
        mesh.add("trees",trunk,[[0,1,3],[1,4,3],[1,2,4],[2,5,4],[2,0,5],[0,3,5]],"wood")


def initialize(cache,profile):
    source=json.loads((cache/"land.geojson").read_bytes())
    land=project(shape(source["geometry"]))
    _CACHE.update(land=land, dem=Elevation(cache),db=sqlite3.connect(f"file:{cache}/features.sqlite?mode=ro",uri=True),
                  heights=sqlite3.connect(f"file:{cache}/heights/heights.sqlite?mode=ro",uri=True),
                  city=load_city_profile(profile,bounds=FRAME.bounds))
    from city_parcel_use import load_parcel_uses
    _CACHE["uses"]=load_parcel_uses(cache) if _CACHE["city"].defaults else {}
    from city_landmarks import landmark_shapes, bridge_deck_height, bridge_corridors, LANDMARK_BUILDING_IDS
    _CACHE.update(landmarks=list(landmark_shapes()),deck=bridge_deck_height,corridors=list(bridge_corridors().values()), replaced=LANDMARK_BUILDING_IDS)


def draw_tile(index):
    i,j=index; x,z=i*TILE,j*TILE
    rect=box(x,z,x+TILE,z+TILE)
    city=_CACHE["city"]; ground=Ground(_CACHE["dem"],x,z)
    bounds=lonlat_bounds(rect.buffer(3))
    rows=[(fid,k,json.loads(tags),project(shapely.from_wkb(g))) for fid,k,tags,g in
          query(_CACHE["db"],"features","t.id,t.kind,t.tags,t.geom",bounds)]
    rows=[(fid,k,t,g) for fid,k,t,g in rows if g.intersects(rect.buffer(3))]
    counts=Counter()
    mesh=Meshes((x,z)); overview=Meshes((x,z)); walls=bytearray()
    areas=sorted([(role,g) for _,kind,t,g in rows if kind=="area" and (role:=area_role(t))],key=lambda a:-a[1].area)
    terrain(mesh,overview,_CACHE["land"].intersection(rect),rect,ground,areas)
    buildings=[(fid,k,t,p) for fid,k,t,g in rows if k in {"building","building_part"} for p in polys(g)]
    building_tree=STRtree([p for _,_,_,p in buildings])
    parts=STRtree([p for _,k,t,p in buildings if k=="building_part" and not t.get("min_height") and not t.get("building:min_level")])
    road_tree=STRtree([g for _,k,t,g in rows if k=="road" and t.get("highway") not in ROAD_SKIP])
    municipal=list(query(_CACHE["heights"],"heights","t.h,t.geom",bounds))
    measured=STRtree([project(shapely.from_wkb(g)) for _,g in municipal])
    values=[h for h,_ in municipal]
    for fid,kind,tags,p in buildings:
        if p.area<1 or not p.intersects(rect):continue
        if fid in _CACHE["replaced"]:
            if rect.covers(p.representative_point()):counts["landmark_replaced_features"]+=1
            continue
        if tags.get("bridge:support") in {"pylon","pier","abutment"} and any(g.distance(p)<15 for g in _CACHE["corridors"]):continue
        center=p.representative_point(); owner=(math.floor(center.x/TILE)==i and math.floor(center.y/TILE)==j)
        if owner: counts[f"input_{kind}"]+=1
        if fid in _CACHE["uses"]:
            tags={**tags,"building:use":_CACHE["uses"][fid]}
            if owner:counts["parcel_use_matches"]+=1
        observed=_meters(tags.get("height")) or _meters(tags.get("building:height"))
        src="mapped_height"
        if not observed or not .5<=observed<600:
            observed=matched_height(p,measured,values)
            src="survey_match"
        levels=_measure(tags.get("building:levels"),0)
        if observed is None:
            observed=levels*3.2 if levels else (3.2 if tags.get("building") in {"shed","garage","garages","roof"} else 8)
            src="mapped_floors" if levels else "inferred_height"
        low=_meters(tags.get("min_height")) or _measure(tags.get("building:min_level"),0)*3.2
        if low>=observed:low=0
        original=p
        if kind=="building" and len(parts.geometries):
            inside=parts.query(p,predicate="intersects")
            children=[q for q in parts.geometries[inside] if q.area>0 and p.intersection(q).area/q.area>.85]
            if children:p=p.difference(shapely.union_all(children))
        if p.is_empty:continue
        if owner:counts[src]+=1
        b=original.bounds; frontage=road_tree.geometries[road_tree.nearest(center)].distance(original) if len(road_tree.geometries) else 100
        baseline=classify(tags,observed,b[2]-b[0],b[3]-b[1],frontage,FAMILIES)
        seed=int(hashlib.sha256(fid.encode()).hexdigest()[:12],16)
        selected=city.classify(baseline,tags,observed,original,seed)
        family=selected["family"]
        style={"seed":seed,"family":family,"pitch":city.pitches.get(family,1.),"wall":city.wall_finish(tags,family,seed)}
        if owner: counts["family_"+family]+=1
        for poly in polys(p):
            shell(mesh,overview,walls,poly,rect,tags,style,observed,low,ground,building_tree,road_tree,counts)
    trees=[]
    vehicle_roads=STRtree([g for _,k,t,g in rows if k=="road" and t.get("highway") in ROAD_WIDTH and t.get("highway") not in WALK])
    for fid,kind,t,g in rows:
        if kind in {"prop","entrance"} and g.geom_type=="Point" and rect.covers(g):
            if (prop(mesh,g,t,ground,vehicle_roads) if kind=="prop" else door(mesh,g,ground,building_tree)):
                counts[kind+"_placed"]+=1
        if kind=="area" and t.get("water") in {"lake","pond","reservoir","basin"}:
            for poly in polys(g):
                # A single water level for an inland water body across all of its cells.
                shore=np.asarray(poly.exterior.coords)[::max(1,len(poly.exterior.coords)//48),:2]
                level=float(np.median(ground.at(shore)))
                for patch in polys(poly.intersection(rect)):
                    xy,f=triangulate(patch)
                    for target in (mesh,overview):target.add("water",xyz(xy,level+.05),f,"sea")
        if kind=="area" and t.get("man_made")=="pier":
            for poly in polys(g.intersection(rect)):
                xy,f=triangulate(poly); mesh.add("roads",xyz(xy,np.maximum(2.,ground.at(xy)+.17)),f,"walk")
        if kind in {"road","rail","waterway"}:
            if draw_road(mesh,overview,g,t,kind,ground,rect,_CACHE.get("deck")):counts[kind+"_tile_records"]+=1
        if kind=="tree" and g.geom_type=="Point" and rect.covers(g):
            h=min(35,_measure(t.get("height"),6+int(hashlib.sha256(fid.encode()).hexdigest()[:2],16)%5))
            trees.append((g.coords[0][:2],h))
    plants(mesh,trees,ground); counts["tree_points"]=len(trees)
    for label,model,role in _CACHE.get("landmarks",()):
        p=np.asarray(model.vertices); faces=np.asarray(model.faces)
        if len(faces)==0 or model.bounds[1,0]<x or model.bounds[0,0]>=x+TILE or model.bounds[1,2]<z or model.bounds[0,2]>=z+TILE:continue
        center=p[faces].mean(axis=1)
        select=(center[:,0]>=x)&(center[:,0]<x+TILE)&(center[:,2]>=z)&(center[:,2]<z+TILE)
        if select.any():
            indices,local=np.unique(faces[select],return_inverse=True)
            for target in (mesh,overview):
                target.add("roads" if role=="asphalt" else "landmarks",p[indices],local.reshape(-1,3),role)
    counts["facade_strips"]=len(walls)//16
    return dict(origin=[x/SCALE,0,z/SCALE],meshes=mesh.pack(),walls=b64(walls)),dict(origin=[x/SCALE,0,z/SCALE],meshes=overview.pack()),dict(counts)
