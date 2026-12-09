"""Check the geometry actually embedded in a city place against the frozen GIS data."""
import argparse
import base64
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
from xml.etree.ElementTree import iterparse

import numpy as np
import shapely
from shapely import box, Point, STRtree, LineString
from shapely.geometry import shape
from PIL import Image

from worldblox.grid import Grid


FRAME = Grid((-122.53, 37.70, -122.34, 37.84))
METRES_PER_STUD = .28
LANDMARKS = ("w24222973", "w431972186", "w558731934", "w28824850", "w30675038",
             "w99202294", "w168942988", "w29902626", "w256442765", "w232321619")
WALL_RECORD = np.dtype([("coords", "<i2", 6), ("floors", "u1"), ("bays", "u1"),
                        ("style", "u1"), ("tint", "u1")])


def read_doc(raw):
    if raw.startswith("z:"):
        compressed=base64.b64decode(raw[2:],validate=True)
        try:
            import zstandard
        except ImportError:
            raw=subprocess.run(["zstd","-qd","-c"],input=compressed,stdout=subprocess.PIPE,check=True).stdout
        else:
            with zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
                raw=reader.read()
    return json.loads(raw)


def records(place):
    """Clear each XML element after use. Hold at most the pieces of one JSON tile."""
    stack = []
    for event, element in iterparse(place, events=("start", "end")):
        if event == "start":
            if element.tag == "Item":
                stack.append({"class": element.get("class"), "name": "", "chunks": []})
            continue
        if stack and element.get("name") in {"Name", "Value"}:
            stack[-1][element.get("name").lower()] = element.text or ""
        if element.tag == "Item":
            obj = stack.pop()
            names = [s["name"] for s in stack]
            if "WorldbloxCity" in names:
                path = names[names.index("WorldbloxCity") + 1:]
                if len(path) == 2 and path[0] in {"Tiles", "Overview"} and obj["class"] == "StringValue":
                    stack[-1]["chunks"].append((obj["name"], obj.get("value", "")))
                elif len(path) == 1 and path[0] in {"Tiles", "Overview"}:
                    raw = obj.get("value") if obj["class"] == "StringValue" else "".join(v for _,v in sorted(obj["chunks"]))
                    yield path[0], obj["name"], read_doc(raw)
                elif path == [] and obj["name"].lower() == "manifest":
                    raw = obj.get("value") if obj["class"] == "StringValue" else "".join(v for _, v in sorted(obj["chunks"]))
                    yield "manifest", obj["name"], read_doc(raw)
                elif len(path) == 1 and path[0].lower() == "manifest" and obj["class"] == "StringValue":
                    stack[-1]["chunks"].append((obj["name"], obj["value"]))
        element.clear()


def decoded(raw, dtype, width):
    data = np.frombuffer(base64.b64decode(raw, validate=True), dtype=dtype)
    if len(data) % width:
        raise ValueError(f"Invalid {dtype} buffer length {len(data)} for width {width}")
    return data.reshape(-1, width)


def source_inputs(cache):
    land = shape(json.loads((cache / "land.geojson").read_bytes())["geometry"])
    pieces = [shapely.transform(p, FRAME.project, interleaved=False) for p in land.geoms]
    buildings = []
    with sqlite3.connect(f"file:{cache}/features.sqlite?mode=ro", uri=True) as db:
        for fid in LANDMARKS:
            row = db.execute("SELECT tags,geom FROM features WHERE id=? AND kind='building'", (fid,)).fetchone()
            if row is None:
                raise ValueError(f"Missing frozen landmark {fid}")
            attrs = json.loads(row[0])
            poly = shapely.transform(shapely.from_wkb(row[1]), FRAME.project, interleaved=False)
            point = poly.representative_point()
            buildings.append({"id": fid, "name": attrs["name"], "mapped_height": attrs.get("height"),
                              "poly": poly, "point": point, "roof": [], "elevations": defaultdict(list)})
    return pieces, buildings


# Named area centers select nearby input geometries without consulting the generated output.
ZONES = {
    "Outer Richmond": (-122.4966, 37.7770),
    "Outer Sunset": (-122.4980, 37.7521),
    "Ocean Beach": (-122.5090, 37.7643),
    "Golden Gate Park": (-122.4693, 37.7697),
    "Southwest and Lake Merced": (-122.4828, 37.7240),
    "Bayview": (-122.3888, 37.7331),
    "Hunters Point": (-122.3747, 37.7278),
    "Southeast Farallon": (-123.0019, 37.6977),
}


def zone_sources(cache):
    probes={}
    with sqlite3.connect(f"file:{cache}/features.sqlite?mode=ro", uri=True) as db:
        for name,(lon,lat) in ZONES.items():
            center=Point(*FRAME.project(lon,lat))
            candidates=defaultdict(list)
            for fid,kind,tags,wkb in db.execute(
                    """SELECT f.id,f.kind,f.tags,f.geom FROM spatial s JOIN features f ON f.rowid=s.id
                       WHERE s.minx<=? AND s.maxx>=? AND s.miny<=? AND s.maxy>=? AND f.kind IN ('road','building')""",
                    (lon+.005,lon-.005,lat+.004,lat-.004)):
                attrs=json.loads(tags)
                if attrs.get("tunnel","no")!="no" or attrs.get("location")=="underground" or attrs.get("bridge","no")!="no":
                    continue
                g=shapely.transform(shapely.from_wkb(wkb),FRAME.project,interleaved=False)
                if kind=="building":
                    if attrs.get("building") in {"roof","shed"} or g.area<12:
                        continue
                    pt=g.representative_point()
                    kind="roof"
                else:
                    if g.geom_type!="LineString" or g.length<6:
                        continue
                    highway=attrs.get("highway")
                    if highway in {"footway","path","pedestrian","steps"}:
                        kind="footway"
                    elif highway in {"residential","primary","secondary","tertiary","service","unclassified","living_street"}:
                        kind="road"
                    else:
                        continue
                    pt=g.interpolate(.5,normalized=True)
                candidates[kind].append((pt.distance(center),fid,pt,attrs))
            for kind,rows in candidates.items():
                _,fid,pt,attrs=min(rows,key=lambda r:(r[0],r[1]))
                probes[name,kind]={"id":fid,"point":pt,"support":defaultdict(list),
                                   "tag_height":attrs.get("height"),"tag_highway":attrs.get("highway")}
    return probes



def nearby_mapped_walk(cache, point):
    """Find a mapped ground-level route in a 150 m square around a bookmark."""
    west,north=FRAME.lonlat(point.x-75,point.y-75)
    east,south=FRAME.lonlat(point.x+75,point.y+75)
    choices=[]
    with sqlite3.connect(f"file:{cache}/features.sqlite?mode=ro",uri=True) as db:
        for fid,tags,wkb in db.execute(
                """SELECT f.id,f.tags,f.geom FROM spatial s JOIN features f ON s.id=f.rowid
                   WHERE s.minx<=? AND s.maxx>=? AND s.miny<=? AND s.maxy>=? AND f.kind='road'""",
                (east,west,north,south)):
            attrs=json.loads(tags)
            if attrs.get("highway") not in {"footway","path","pedestrian","steps","residential","living_street","service","cycleway"} or attrs.get("tunnel","no")!="no":
                continue
            geom=shapely.transform(shapely.from_wkb(wkb),FRAME.project,interleaved=False)
            choices.append((geom.distance(point),fid,attrs.get("highway")))
    if choices:
        distance,fid,kind=min(choices)
        return dict(id=fid,highway=kind,distance_m=round(distance,2))
    return None



def survey_samples(cache):
    """Get public USGS 1 m ground-height controls from the 2023 SF LiDAR project."""
    import rasterio
    from pyproj import Transformer
    from urllib.request import Request, urlopen
    source="https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/CA_SanFrancisco_B23/TIFF/"
    observations={}
    sources={}
    probes=zone_sources(cache)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT=30):
        for x in (54,55):
            for y in (418,419):
                name=f"USGS_1M_10_x{x}y{y}_CA_SanFrancisco_B23.tif"
                url=source+name
                with urlopen(Request(url,method="HEAD"),timeout=30) as head:
                    etag=head.headers.get("ETag")
                with rasterio.open("/vsicurl/"+url) as ds:
                    to_raster=Transformer.from_crs(4326,ds.crs,always_xy=True)
                    sources[name]={"url":url,"etag":etag,"crs":str(ds.crs),"pixel_size_m":list(ds.res),
                                   "nodata":ds.nodata,"unit":list(ds.units)}
                    for (zone,kind),pr in probes.items():
                        pt=pr["point"]; lon,lat=FRAME.lonlat(pt.x,pt.y)
                        xx,yy=to_raster.transform(lon,lat)
                        if not (ds.bounds.left<=xx<ds.bounds.right and ds.bounds.bottom<yy<=ds.bounds.top):
                            continue
                        h=next(ds.sample([(xx,yy)],indexes=1,masked=True))[0]
                        if not np.ma.is_masked(h):
                            row,col=ds.index(xx,yy)
                            observations[pr["id"]]={"elevation_m":float(h),"tile":name,"row":int(row),"col":int(col),
                                                   "lon_lat":[float(lon),float(lat)]}
    out={"product":"USGS 3DEP 1 m DEM, CA_SanFrancisco_B23, published 2024-08-26",
         "interpretation":"Nearest 1 m source pixel. Raw differences can include vertical datum, grid and epoch offsets.",
         "sources":sources,"observations":observations}
    (cache/"qa-reference-usgs.json").write_text(json.dumps(out,indent=2)+"\n")
    return len(observations)


def reference_dem(cache, point):
    """Decode the four nearest pixels of the original Terrarium PNGs at this coordinate."""
    lon,lat=FRAME.lonlat(point.x,point.y)
    u=(lon+180)/360*(1<<22)-.5
    v=(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*(1<<22)-.5
    xx,yy=int(np.floor(u)),int(np.floor(v))
    total=0.
    for x in (xx,xx+1):
        for y in (yy,yy+1):
            with Image.open(cache/"terrain/14"/str(x//256)/f"{y//256}.png") as im:
                red,green,blue=im.convert("RGB").getpixel((x%256,y%256))
            total+=(1-abs(u-x))*(1-abs(v-y))*(red*256+green+blue/256-32768)
    return total


def projected_triangles(t):
    return shapely.polygons(t[:, :, [0, 2]])


def point_hits(tris, point):
    """Barycentric vertical intersections in metres, used for walking and roof probes."""
    x,z = point.x,point.y
    local = tris[(tris[:,:,0].min(axis=1) <= x + 1e-7) & (tris[:,:,0].max(axis=1) >= x - 1e-7) &
                 (tris[:,:,2].min(axis=1) <= z + 1e-7) & (tris[:,:,2].max(axis=1) >= z - 1e-7)]
    if not len(local):
        return []
    a,b,c = local[:,0],local[:,1],local[:,2]
    den = (b[:,0]-a[:,0])*(c[:,2]-a[:,2])-(c[:,0]-a[:,0])*(b[:,2]-a[:,2])
    ok = abs(den) > 1e-7
    if not ok.any():
        return []
    a,b,c,den=a[ok],b[ok],c[ok],den[ok]
    u = ((x-a[:,0])*(c[:,2]-a[:,2])-(z-a[:,2])*(c[:,0]-a[:,0]))/den
    v = ((z-a[:,2])*(b[:,0]-a[:,0])-(x-a[:,0])*(b[:,2]-a[:,2]))/den
    inside = (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1+1e-6)
    return (a[:,1] + u*(b[:,1]-a[:,1]) + v*(c[:,1]-a[:,1]))[inside].tolist()


def edge_intervals(local, width_dm):
    result = defaultdict(set)
    for label,axis,fixed,along in (("west",0,0,2),("east",0,width_dm,2),("north",2,0,0),("south",2,width_dm,0)):
        for first,second in ((0,1),(1,2),(2,0)):
            a,b = local[:,first],local[:,second]
            on = (a[:,axis] == fixed) & (b[:,axis] == fixed) & (a[:,along] != b[:,along])
            for pa,pb in zip(a[on],b[on]):
                if pa[along] > pb[along]:
                    pa,pb=pb,pa
                result[label].add(tuple(map(int,(pa[along],pb[along],pa[1],pb[1]))))
    return result


def compare_edges(a, b):
    # Compare a partition formed by endpoints from both sides. This handles T junctions.
    a,b = sorted(a),sorted(b)
    points = sorted({t for edge in a+b for t in edge[:2]})
    checks=0
    missing=largest=0.
    unmatched=[]
    i=j=0
    for lo,hi in zip(points,points[1:]):
        mid = (lo+hi)/2
        while i<len(a) and a[i][1]<=mid:
            i+=1
        while j<len(b) and b[j][1]<=mid:
            j+=1
        pair = [side[k] if k<len(side) and side[k][0]<=mid<side[k][1] else None for side,k in ((a,i),(b,j))]
        if all(pair):
            for station in (lo,mid,hi):
                y = [p[2]+(p[3]-p[2])*(station-p[0])/(p[1]-p[0]) for p in pair]
                largest=max(largest,abs(y[0]-y[1])/10)
                checks+=1
        elif any(pair):
            missing+=(hi-lo)/10
            unmatched.append((lo/10,hi/10))
    return checks, largest, missing, unmatched


def audit(place,cache):
    pieces, landmarks = source_inputs(cache)
    zone_probes=zone_sources(cache)
    land_tree = STRtree(pieces)
    markers = {}
    pyramid_base=[]
    pyramid_apex=-np.inf
    bridge_probes=[]
    for name,coordinates,levels in [
        ("Golden Gate main span",((-122.47789123,37.81401449),(-122.47923353,37.82550269)),[82.57]),
        ("Bay Bridge west span",((-122.38582312,37.79075314),(-122.38064765,37.79558805)),[74.,63.3]),
    ]:
        start,end=np.array([FRAME.project(*p) for p in coordinates]); axis=end-start
        lateral=np.array([axis[1],-axis[0]])/np.linalg.norm(axis)
        for offset in (-6.,0.,6.):
            bridge_probes.append({"name":name,"offset_m":offset,"expected_road_y_m":levels,
                                  "point":Point(*((start+end)/2+offset*lateral)),"hits":[]})
    gate_data=json.loads(Path(__file__).with_name("bridge-decks.geojson").read_bytes())
    gate_outline=shapely.union_all([shapely.transform(shape(f["geometry"]),FRAME.project,interleaved=False)
                          for f in gate_data["features"] if f["properties"]["bridge"]=="golden-gate"])
    gate_start=np.array(FRAME.project(-122.47789123,37.81401449))
    axis=np.array(FRAME.project(-122.47923353,37.82550269))-gate_start
    axis/=np.linalg.norm(axis)
    cut=LineString([gate_start-axis*5000,gate_start+axis*5000]).intersection(gate_outline)
    station=max((shapely.get_coordinates(cut)-gate_start)@axis)
    gate_cut=[{"offset_m":off,"point":Point(*(gate_start+(station+off)*axis)),"hits":[]} for off in (-12,-2,2,12)]
    manifest = None
    seen = {"Tiles":set(), "Overview":set()}
    origins={}
    overview_ground_hits=np.zeros(len(pieces),bool)
    inventory=[]
    overview=Counter()
    ground_area=np.zeros(len(pieces)); supported=np.zeros(len(pieces),bool)
    reps=[p.representative_point() for p in pieces]
    total_expected=sum(p.area for p in pieces)
    overall=Counter()
    edges={}
    issues=[]
    def issue(text):
        if len(issues)<150:
            issues.append(text)
    def initialize(doc):
        if doc["metersPerStud"] != METRES_PER_STUD:
            raise ValueError(f"Unexpected scale {doc['metersPerStud']}")
        palette=np.asarray(doc["palette"])
        if palette.ndim!=2 or palette.shape[1]!=3 or not 1<=len(palette)<=256 or np.any((palette<0)|(palette>255)):
            raise ValueError("Invalid published RGB palette")
        for m in [{"name":"Initial spawn","position":doc["spawn"]},*doc["bookmarks"]]:
            x,y,z=np.array(m["position"])*METRES_PER_STUD
            markers[m["name"]]={"point":Point(x,z),"requested_y":y,"support":defaultdict(list)}
        return doc
    for folder,key,doc in records(place):
        if folder == "manifest":
            if manifest is None:
                manifest=initialize(doc)
            continue
        if manifest is None:
            manifest=initialize(next(d for p,_,d in records(place) if p=="manifest"))
        if key in seen[folder]:
            issue(f"Duplicate {folder} item {key}")
        seen[folder].add(key)
        origin = np.asarray(doc["origin"],float)*METRES_PER_STUD
        if origin.shape!=(3,) or not np.isfinite(origin).all():
            raise ValueError("Invalid absolute origin in "+key)
        tile=round(manifest["tileSizeStuds"]*METRES_PER_STUD)
        col,row=np.rint(origin[[0,2]]/tile).astype(int)
        x,z=col*tile,row*tile
        if np.max(abs(origin-np.array([x,0,z])))>1e-5:
            issue(f"Origin off grid {key}")
        rect=box(x,z,x+tile,z+tile)
        land_here=land_tree.query(rect,predicate="intersects")
        buildings_here=[s for s in landmarks if s["poly"].intersects(rect)]
        markers_here=[v for v in markers.values() if rect.covers(v["point"])]
        zone_here=[p for p in zone_probes.values() if rect.covers(p["point"])]
        per=Counter()
        local_edges=defaultdict(set)
        split_area=0.
        for mesh in doc["meshes"]:
            kind=mesh["kind"]; v=decoded(mesh["v"],"<i2",3); f=decoded(mesh["f"],"<u2",3)
            colors=decoded(mesh["c"],"u1",1) if "c" in mesh else None
            if not len(v) or not len(f) or f.max()>=len(v):
                raise ValueError(f"{folder}/{key}/{kind} contains empty geometry or invalid indices")
            if colors is not None and (len(colors)!=len(f) or colors.max()>=len(manifest["palette"])):
                raise ValueError(f"Color index out of range at {folder}/{key}/{kind}")
            t=v[f].astype("int64")
            normals=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
            degenerate=int((~normals.any(axis=1)).sum())
            if degenerate:
                issue(f"{folder}/{key}/{kind} contains {degenerate} degenerate triangles")
            per["vertices"]+=len(v); per["triangles"]+=len(f); per["meshes"]+=1
            per[kind+"_triangles"]+=len(f)
            if folder == "Overview":
                if kind=="ground":
                    for k in land_here:
                        if rect.covers(reps[k]) and point_hits(t*.1+origin,reps[k]):
                            overview_ground_hits[k]=True
                continue
            absolute=t*.1+origin
            if kind=="roads":
                lo=absolute.min(axis=(0,1)); hi=absolute.max(axis=(0,1))
                for bp in bridge_probes+gate_cut:
                    pt=bp["point"]
                    if lo[0]<=pt.x<=hi[0] and lo[2]<=pt.y<=hi[2]:
                        bp["hits"].extend(point_hits(absolute,pt))
            if kind in {"roads","ground","parks","buildings","landmarks"}:
                for mark in markers_here+zone_here:
                    mark["support"][kind].extend(point_hits(absolute,mark["point"]))
            for b in buildings_here:
                if kind in {"ground","buildings","landmarks"}:
                    b["elevations"][kind].extend(point_hits(absolute,b["point"]))
                if kind=="landmarks" and b["id"]=="w24222973":
                    # The city's designated landmark rests on an open truss. Collect its
                    # ground-contact envelope separately from the amount of solid material.
                    points=v.astype(float)*.1+origin
                    near=shapely.covers(b["poly"].buffer(3),shapely.points(points[:,0],points[:,2]))
                    local=points[near]
                    if len(local):
                        pyramid_apex=max(pyramid_apex,float(local[:,1].max()))
                        pyramid_base.extend(local[local[:,1]<7][:,[0,2]].tolist())
                if kind=="buildings" or (kind=="landmarks" and b["id"] in {"w24222973","w28824850"}):
                    w,s,e,n=b["poly"].bounds
                    relevant=(absolute[:,:,0].max(axis=1)>=w)&(absolute[:,:,0].min(axis=1)<=e)&(absolute[:,:,2].max(axis=1)>=s)&(absolute[:,:,2].min(axis=1)<=n)&(normals[:,1]!=0)
                    if relevant.any():
                        polys=projected_triangles(absolute[relevant])
                        polys=polys[shapely.covers(b["poly"].buffer(.08),shapely.centroid(polys))]
                        b["roof"].extend(polys.tolist())
            if kind=="ground":
                for d,values in edge_intervals(t,tile*10).items():
                    local_edges[d].update(values)
                if (normals[:,1]<0).any():
                    issue(f"Downward ground faces in {key}")
                areas=np.abs(normals[:,1])*.005
                split_area+=areas.sum()
                if len(land_here)==1:
                    ground_area[land_here[0]]+=areas.sum()
                elif len(land_here)>1:
                    cent=absolute.mean(axis=1)
                    owners=STRtree([pieces[k] for k in land_here]).nearest(shapely.points(cent[:,0],cent[:,2]))
                    for j,k in enumerate(land_here):
                        ground_area[k]+=areas[owners==j].sum()
                elif areas.sum()>1:
                    issue(f"Ground outside city in {key}")
                for k in land_here:
                    if rect.covers(reps[k]) and point_hits(absolute,reps[k]):
                        supported[k]=True
        if folder=="Overview":
            overview.update(per)
            continue
        if (col,row) in edges:
            issue(f"Two detail tiles share position {col,row}")
        edges[col,row]=local_edges
        origins[key]=[float(x),float(z)]
        strips=np.frombuffer(base64.b64decode(doc["walls"],validate=True),dtype=WALL_RECORD)
        if len(strips):
            coord=strips["coords"].astype("int32")
            if ((strips["floors"]==0)|(strips["bays"]==0)|(strips["tint"]>=len(manifest["palette"]))|
                    (coord[:,5]<=coord[:,4])|((coord[:,0]==coord[:,2])&(coord[:,1]==coord[:,3]))).any():
                issue(f"Invalid facade record in {key}")
        per["facade_strips"]=len(strips)
        expected=sum(pieces[i].intersection(rect).area for i in land_here)
        inventory.append(dict(id=key,ground_area_m2=round(split_area,3),expected_land_m2=round(expected,3),**per))
        if expected>0 and abs(split_area-expected)>max(30,expected*.008):
            issue(f"Tile {key} land area drift {split_area-expected:.2f} m2")
        overall.update(per)
    if manifest is None:
        raise ValueError("City manifest is absent")
    declared={str(t['id']) for t in manifest['tiles']}
    if seen["Tiles"]!=declared or len(declared)!=len(manifest["tiles"]):
        issue("Detailed payload ID inventory disagrees with manifest")
    needed_overview={t["id"] for t in inventory if t.get("ground_triangles",0)>0 or t.get("landmarks_triangles",0)>0}
    if not needed_overview.issubset(seen["Overview"]) or not seen["Overview"].issubset(declared):
        issue(f"Overview ID inventory inconsistent: missing required={len(needed_overview-seen['Overview'])}, undeclared={len(seen['Overview']-declared)}")
    for t in manifest['tiles']:
        if t['id'] in origins:
            calc=np.asarray(origins[t['id']])+tile/2
            if np.max(abs(np.asarray(t['center'])*METRES_PER_STUD-calc))>.01:
                issue(f"Declared tile center differs from payload for {t['id']}")
    seam_checks=pairs=0; worst=unpaired=unmatched_interior=0.
    for (x,z),edge in edges.items():
        for own,other,key in (('east','west',(x+1,z)),('south','north',(x,z+1))):
            if key not in edges:
                continue
            n,delta,miss,gaps=compare_edges(edge[own],edges[key][other])
            for lo,hi in gaps:
                mid=(lo+hi)/2
                if own=="east":
                    probes=[Point((x+1)*tile+offset,z*tile+mid) for offset in (-.2,.2)]
                else:
                    probes=[Point(x*tile+mid,(z+1)*tile+offset) for offset in (-.2,.2)]
                if all(len(land_tree.query(pt,predicate="within")) for pt in probes):
                    unmatched_interior+=hi-lo
            seam_checks+=n; pairs+=int(n>0); worst=max(worst,delta); unpaired+=miss
    if unmatched_interior>.15:
        issue(f"Unpaired terrain seams inside mapped land total {unmatched_interior:.2f} m")
    if worst>.11:
        issue(f"Ground seam height mismatch {worst:.3f} m")
    component_report=[]
    for i,g in enumerate(pieces):
        row=dict(component=i,source_m2=round(g.area,2),actual_m2=round(ground_area[i],2),
                 area_ratio=round(ground_area[i]/g.area,6),interior_ground_hit=bool(supported[i]),overview_interior_ground_hit=bool(overview_ground_hits[i]))
        if not supported[i] or not overview_ground_hits[i] or abs(ground_area[i]/g.area-1)>.01:
            issue(f"Land component {i} coverage {row}")
        component_report.append(row)
    landmark_report=[]
    for b in landmarks:
        geom = shapely.union_all(b['roof'])
        source=b['poly']; overlap=geom.intersection(source).area
        union=geom.union(source).area
        y={k:round(max(v),3) for k,v in b['elevations'].items() if v}
        row=dict(id=b['id'],name=b['name'],mapped_height=b['mapped_height'],footprint_iou=round(overlap/union,5),
                 source_footprint_m2=round(source.area,2),roof_projected_m2=round(geom.area,2),triangle_hits_m=y)
        if b["id"]=="w24222973" and pyramid_base:
            envelope=shapely.multipoints(pyramid_base).convex_hull
            rectangle=envelope.minimum_rotated_rectangle
            corners=np.asarray(rectangle.exterior.coords)
            dims=np.linalg.norm(np.diff(corners,axis=0),axis=1)[:2]
            apex=pyramid_apex-y["ground"] if "ground" in y else None
            displacement=rectangle.centroid.distance(source.centroid)
            row["open_truss_base"]={"published_width_m":53.0,"packed_envelope_widths_m":np.round(dims,2).tolist(),
                                   "centroid_distance_to_mapped_footprint_m":round(displacement,2),
                                   "roof_projection_iou_reported_separately":True,
                                   "reference_apex_above_ground_m":260.0,"packed_apex_above_ground_m":round(apex,2) if apex is not None else None}
            if max(abs(dims-53))>2 or displacement>3 or apex is None or abs(apex-260)>2:
                issue(f"Transamerica independent envelope or pinnacle check failed: {row['open_truss_base']}")
            if "buildings" in y:
                issue("Transamerica retains an overlapping generic building shell")
        elif row['footprint_iou']<.95 or not ({"buildings","landmarks"} & y.keys()):
            issue(f"Landmark footprint coverage {b['name']}: {row['footprint_iou']}")
        landmark_report.append(row)
    travel=[]
    for name,v in markers.items():
        heights={k:round(max(vs),3) for k,vs in v['support'].items() if vs}
        walk=[h for k,h in heights.items() if k in {'roads','parks','ground'}]
        travel.append(dict(name=name,xz_m=[round(v['point'].x,3),round(v['point'].y,3)],
                           requested_y_m=round(v['requested_y'],3),support_y_m=heights,
                           nearest_mapped_walk=nearby_mapped_walk(cache,v["point"])))
        if not walk:
            issue(f"No walkable mesh below travel location {name}")
        if walk and heights.get('buildings',-np.inf)>max(walk)+1:
            issue(f"Travel location under building roof: {name}")
    bridge_report=[]
    for b in bridge_probes:
        got=sorted(set(round(h,2) for h in b["hits"]))
        errors=[round(min(abs(h-expected) for h in got),3) if got else None for expected in b["expected_road_y_m"]]
        bridge_report.append({"site":b["name"],"lateral_offset_m":b["offset_m"],"road_surface_hits_m":got,
                              "frozen_design_decks_m":b["expected_road_y_m"],"closest_errors_m":errors})
        if any(e is None or e>.8 for e in errors):
            issue(f"Bridge deck probe disagrees with frozen geometry {b['name']} at {b['offset_m']} m: {got}")
    gate_cut_checks=[]
    for bp in gate_cut:
        hits=sorted(set(round(h,2) for h in bp["hits"]))
        gate_cut_checks.append({"signed_m_from_county_deck_edge":bp["offset_m"],"deck_triangle_hits_m":hits})
        if bool(hits)!=(bp["offset_m"]<0):
            issue(f"Golden Gate centerline cutoff probe {bp['offset_m']} m: {hits}")
    survey_file=cache/"qa-reference-usgs.json"
    survey=json.loads(survey_file.read_bytes()).get("observations",{}) if survey_file.exists() else {}
    by_zone=defaultdict(dict)
    for (zone,kind),p in zone_probes.items():
        pt=p["point"]; lon,lat=FRAME.lonlat(pt.x,pt.y)
        heights={k:round(max(vs),3) for k,vs in p["support"].items() if vs}
        dem=reference_dem(cache,pt)
        ground=heights.get("ground"); on_ground=ground is not None
        expected_mesh="buildings" if kind=="roof" else "roads"
        if expected_mesh not in heights:
            issue(f"{zone} {p['id']} missing {expected_mesh} surface")
        ref=survey.get(p["id"],{}).get("elevation_m")
        by_zone[zone][kind]={"id":p["id"],"usgs_1m_ground_control_m":ref,
                              "mesh_minus_usgs_1m_m":round(ground-ref,3) if on_ground and ref is not None else None,"lon_lat":[round(float(lon),7),round(float(lat),7)],
                              "mapped_height":p["tag_height"],"mapped_highway":p["tag_highway"],
                              "triangle_hits_m":heights,"terrain_raster_m":round(dem,3),
                              "mesh_minus_terrain_source_m":round(ground-dem,3) if on_ground else None,
                              "roof_above_ground_m":round(heights["buildings"]-ground,3) if on_ground and "buildings" in heights else None}
    return dict(place=place.name,meters_per_stud=METRES_PER_STUD,detail_tiles=len(seen['Tiles']),
                overview_tiles=len(seen['Overview']),detail_counts=dict(overall),overview_counts=dict(overview),
                land_source_m2=round(total_expected,2),ground_triangle_projection_m2=round(ground_area.sum(),2),
                land_components=component_report,ground_seams=dict(adjacent_ground_tile_pairs=pairs,interpolated_height_checks=seam_checks,
                max_vertical_difference_m=worst,unpaired_edge_length_m=round(unpaired,3),unpaired_inside_source_land_m=round(unmatched_interior,3)),
                landmarks=landmark_report,bridges=bridge_report,golden_gate_county_edge=gate_cut_checks,travel=travel,geographic_spot_checks=dict(by_zone),issues=issues,tiles=inventory)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("place",type=Path,nargs="?")
    p.add_argument("--prime-survey-check",action="store_true",help="Cache optional 1 m USGS controls; pass without a place to stop there")
    p.add_argument("--cache",type=Path,default=Path(".cache/san-francisco"))
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.prime_survey_check:
        print(f"Cached {survey_samples(a.cache)} USGS control points")
        if a.place is None:
            return
    if a.place is None or a.output is None:
        p.error("provide a place and --output to verify a package")
    result=audit(a.place,a.cache)
    with a.place.open("rb") as f:
        digest=sha256()
        while data:=f.read(1024*1024):
            digest.update(data)
    result["place_sha256"]=digest.hexdigest()
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k in ("detail_tiles","ground_seams","detail_counts","issues")}))
    if result["issues"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
