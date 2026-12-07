"""Evidence-aware facade profiles and deterministic wall layout."""
import hashlib
import math

import numpy as np
from shapely import LineString, Point, STRtree, orient_polygons

from campus_catalog import FAMILIES, classify as choose_family, compose_family, station_fraction, variant
from streetscape import cadence
from worldblox.buildings import _meters
from worldblox.facade_support import covers_module, level_eave, wall_surface
from worldblox.roof_fit import roof_observation_mask
from worldblox.terrain_fit import raster_centers

VERSION = "berkeley-pilot-v1"
PROFILES = {
    "academic": ("Fanlight", 3.25, 3.65),
    "modern": ("Sash", 2.8, 3.25),
    "storefront": ("Sash", 3.05, 3.1),
    "generic": ("Sash", 3.5, 3.35),
}
COMPOSED_WINDOWS = {
    "classical_masonry": ("StoneTwin", "TallSash", "Fanlight"),
    "arched_masonry": ("Fanlight", "TallSash", "StoneTwin"),
    "concrete_fins": ("ConcreteFin", "GridWindow", "StudioBay"),
    "modern_grid": ("StudioBay", "GridWindow", "StudioBay"),
    "brick_residential": ("BrickTwin", "TallSash", "Fanlight"),
    "residential_bays": ("BayWindow", "TallSash", "BrickTwin"),
    "wood_residential": ("TallSash", "Sash", "BrickTwin"),
    "street_retail": ("BrickTwin", "TallSash", "BrickTwin"),
    "restrained": ("TallSash", "BrickTwin", "TallSash"),
    "service": ("Ribbon", "Ribbon", "GridWindow"),
}


def typical_roof_height(triangles, fallback):
    a,b,c = triangles.transpose(1,0,2)
    area = np.cross(b-a,c-a)[:,1]
    roofs = area > 1e-7
    if not roofs.any():
        return fallback
    levels = triangles[roofs,:,1].mean(axis=1)
    order = np.argsort(levels)
    weight = np.cumsum(area[roofs][order])
    return float(levels[order[np.searchsorted(weight,weight[-1]*.57)]])


def add_composition_trim(placements, wall, role, profile, coverage, grade, levels, horizontal_origin, kit_bounds,
                         *, ground_at=None, inferred_entry=None):
    """Anchor plinths, floor bands and pilasters to the wall's measured envelope."""
    if role not in {"front","side"} or profile in {"street_retail","service"}:
        return
    span, axis, out, a = (wall[k] for k in ("length","axis","out","a"))
    if span < 4:
        return
    entries = [float(np.dot(d.origin-a,axis)) for d in wall["doors"]]
    if role == "front" and not entries:
        entries = [span/2 if inferred_entry is None else inferred_entry]
    cuts = sorted({.18,span-.18} | {max(.18,min(span-.18,s+d)) for s in entries for d in (-1.75,1.75)})

    def add(kit, station, elevation, widths, scale_y, key):
        bounds = kit_bounds[kit]
        scale = widths/np.ptp(bounds[:,0])
        if covers_module(coverage,station,elevation,bounds*[1,scale_y,1],scale):
            xy = a+station*axis+out*.042-horizontal_origin
            placements.append(dict(id=f"trim-{wall['id']}-{key}",kit=kit,wall=wall["id"],feature=wall["id"].rsplit("-",2)[0],
                                   xyz=[xy[0],elevation,xy[1]],along=axis.tolist(),widthScale=scale,heightScale=scale_y))

    for j,(start,end) in enumerate(zip(cuts[:-1],cuts[1:])):
        size=end-start
        if size >= .7 and not any(abs((start+end)/2-s)<1.75 for s in entries):
            if ground_at is None:
                add("BaseCourse",(start+end)/2,grade+.39,size,1.,f"base-{j}")
            else:
                runs = np.linspace(start,end,max(2,math.ceil(size/3.5)+1))
                height = ground_at(a+runs[:,None]*axis+out*.10)
                for k,(left,right) in enumerate(zip(runs[:-1],runs[1:])):
                    # Follow surveyed grade and avoid tall bands that bridge a downhill wall.
                    low,high = sorted(height[k:k+2])
                    if right-left>.45 and high-low<.37:
                        add("BaseCourse",(left+right)/2,low+.12,right-left-.02,.72,f"base-{j}-{k}")
    if len(levels)>2 and profile in {"classical_masonry","arched_masonry","brick_residential","concrete_fins"}:
        elevation=levels[1]-.13
        if elevation>grade+2.15:
            add("BeltCourse",span/2,elevation,span-.45,1.,"floor-band")
    if profile in {"classical_masonry","arched_masonry","concrete_fins"} and span>=9 and role=="front":
        first,last=levels[1],levels[-1]
        if last-first>3.:
            for j, station in enumerate((.53,span-.53)):
                add("WallPier",station,(first+last)/2,.48,(last-first-.4)/2.25,f"pier-{j}")


def classify(tags, width, depth, height, optical, prior):
    use = tags.get("building", "")
    store = bool(tags.get("shop")) or use in ("retail","commercial") or tags.get("amenity") in ("restaurant","cafe")
    academic = use in ("university","school","college","civic","church")
    modern = use in ("apartments","office","dormitory") or height >= 18
    scores = {"academic": .15, "modern": .15, "storefront": .15, "generic": .35}
    if academic:
        scores["academic"] += .9
    if store:
        scores["storefront"] += 1.1
    if modern:
        scores["modern"] += .75
    tag_only = max(scores,key=scores.get)
    for label in scores:
        scores[label] += .4*prior.get(label,0)
    if width > 16 and depth > 11 and 7 <= height <= 17:
        scores["academic"] += .17
    if width < 13 and store:
        scores["storefront"] += .22
    if optical:
        max_optical=max(optical.values())
        weights={key:math.exp(max(-50,value-max_optical)) for key,value in optical.items()}
        total=sum(weights.values())
        for key in scores:
            scores[key] += .68*weights[key]/total
    ordered = sorted(scores,key=scores.get,reverse=True)
    best = ordered[0]
    return dict(kit=best,tag_only=tag_only,score_margin=round(scores[best]-scores[ordered[1]],3),
                sources=["osm-tags","metric-shape","berkeley-type-references"] +
                (["building-reference-embedding"] if optical else []))


def floor_count(tags, height, spacing):
    try:
        known = int(tags.get("building:levels",""))
    except ValueError:
        known = 0
    feasible = max(1, min(12, int(height / 2.6)))
    if 1 <= known <= feasible:
        return known, "mapped building:levels"
    return max(1,min(feasible,round(height/spacing))), "inferred from height and profile"


def nearest_path(roads, point):
    if len(roads.geometries)==0:
        return 80.
    return roads.geometries[roads.nearest(point)].distance(point)


def street_index(scenery):
    return STRtree([f.centerline if f.centerline is not None else f.geometry
                    for f in scenery.features if f.kind=="road" and
                    f.tags.get("highway") not in {"steps","service"}])


def pedestrian_ends(scenery):
    points, vectors = [], []
    for feature in scenery.features:
        line = feature.centerline
        highway = feature.tags.get("highway")
        if line is None or line.geom_type!="LineString" or line.length<1.25:
            continue
        if feature.kind!="steps" and highway not in {"footway","path","pedestrian"}:
            continue
        for corner,look in ((0,.85),(line.length,line.length-.85)):
            end = line.interpolate(corner)
            away = np.array(line.interpolate(look).coords[0])-np.array(end.coords[0])
            length = np.linalg.norm(away)
            if length>.4:
                points.append(end)
                vectors.append((away/length,feature.kind=="steps" or highway=="steps",str(feature.id)))
    return STRtree(points), vectors


def approach_on_wall(ends, vectors, start, end, axis, out, span):
    wall = LineString((start,end))
    choices = []
    for key in ends.query(wall.buffer(2.25)):
        point = ends.geometries[key]
        away,steps,way = vectors[key]
        delta = np.array(point.coords[0])-start
        station,distance = float(delta@axis),float(delta@out)
        reach = 2.23 if steps else 1.12
        alignment = .87 if distance>1.12 else .70
        if 1.12<station<span-1.12 and -.38<=distance<=reach and away@out>alignment:
            choices.append((not steps,abs(distance),way,station))
    if choices:
        _,_,way,station = min(choices)
        return station,way
    return None


def plan_building_families(features, scenery, survey, catalog):
    """Assign one architectural family to each parent before fitting roofs or facade bays."""
    from shapely import contains_xy

    paths = street_index(scenery)
    result, by_parent = {}, {}
    precinct = catalog.get("campus_precinct")
    city = catalog.get("city")
    survey_year = survey.provenance.get("surface_survey_end_year",2021)
    for ident,polygon,tags in sorted(features,key=lambda item:(-item[1].area,item[0])):
        parent = catalog["identities"].get(ident,ident)
        if parent not in by_parent:
            center = polygon.representative_point()
            grade = float(survey.ground(center.x,center.y))
            spacing = max(2.,np.sqrt(polygon.area/1200))
            xy = raster_centers(polygon.bounds,spacing,(.5,.5))
            xy = xy[contains_xy(polygon.buffer(-.6),*xy.T)]
            altitude = survey.surface(*xy.T)
            mask = np.isfinite(altitude)&(altitude>survey.ground(*xy.T)+2.)
            keep = roof_observation_mask(survey,xy)
            if keep is not None:
                mask &= keep
            date = tags.get("start_date","")[:4]
            stale = date.isdigit() and int(date)>survey_year
            values = altitude[mask] if not stale else np.empty(0)
            floors = tags.get("building:levels","")
            height = float(np.quantile(values,.56)-grade) if len(values)>=10 else (int(floors)*3.2 if floors.isdigit() else 8.)
            if city is not None and len(values) < 10:
                height = _meters(tags.get("height")) or _meters(tags.get("building:height")) or height
            a,b,c,d = polygon.bounds
            planned = choose_family(tags,height,c-a,d-b,nearest_path(paths,polygon),catalog["by_family"])
            seed = int(hashlib.sha256((VERSION+":"+parent).encode()).hexdigest()[:12],16)
            if city is None:
                by_parent[parent] = compose_family(planned,tags,height,polygon,seed,
                                                   campus=precinct is not None and precinct.covers(center))
            else:
                by_parent[parent] = city.classify(planned,tags,height,polygon,seed)
        result[ident] = by_parent[parent]
    return result


def layout(sections, features, grid, scenery, survey, origin, vision, kit_bounds, *, tags_only=False,
           catalog_data=None, continuous_trim=False, art_directed=False, planned_families=None, roof_eaves=None,
           detailed=False, streetscape=False):
    polygons = [p for _,p,_ in features]
    ids = [i for i,_,_ in features]
    buildings = STRtree(polygons)
    paths = street_index(scenery)
    ends, vectors = pedestrian_ends(scenery) if detailed else (None, ())
    placements, anchors, diagnostics = [], [], []
    horizontal_origin = origin[[0, 2]]
    building_styles = {}
    if catalog_data:
        for fid, piece, poly, tags, top, tile, host_triangles in sorted(sections, key=lambda s: -s[2].area):
            parent = catalog_data["identities"].get(fid, fid)
            if parent in building_styles:
                continue
            center = poly.representative_point()
            minx,minz,maxx,maxz = poly.bounds
            grade = float(survey.ground(center.x,center.y))-origin[1]
            if art_directed:
                top = typical_roof_height(host_triangles,top)
            if roof_eaves and (fid,piece) in roof_eaves:
                top = roof_eaves[(fid,piece)]-origin[1]+.12
            logits = catalog_data["image_scores"].get(parent) if not tags_only else None
            result = choose_family(tags,top-grade,maxx-minx,maxz-minz,nearest_path(paths,poly),
                                   catalog_data["by_family"],logits)
            seed = int(hashlib.sha256((VERSION+":"+parent).encode()).hexdigest()[:12],16)
            if planned_families and fid in planned_families:
                result = planned_families[fid]
            elif art_directed:
                precinct = catalog_data.get("campus_precinct")
                result = compose_family(result,tags,top-grade,poly,seed,
                                        campus=precinct is not None and precinct.covers(center))
            style = variant(catalog_data,result["family"],seed)
            city = catalog_data.get("city")
            if city is not None:
                style = {**style, "pitch": style["pitch"] * city.pitches.get(result["family"], 1.)}
            count, source = floor_count(tags,top-grade,FAMILIES[result["family"]].floor_m)
            building_styles[parent] = result, style, grade, top-.4, count, source
    for fid, piece, poly, tags, top, tile, triangles in sections:
        if fid.split(":")[0]=="w24024509" or tags.get("name")=="South Hall":
            continue
        poly = orient_polygons(poly)
        minx,minz,maxx,maxz = poly.bounds
        center = poly.representative_point()
        height = top + origin[1] - float(survey.ground(center.x,center.y))
        if height<2.8:
            continue
        if catalog_data:
            parent = catalog_data["identities"].get(fid, fid)
            result, style, base, common_top, floors, level_source = building_styles[parent]
            if roof_eaves and (fid,piece) in roof_eaves:
                eave = roof_eaves[(fid,piece)]-origin[1]-.12
                if eave < common_top:
                    common_top = eave
                    floors,level_source = floor_count(tags,common_top-base,FAMILIES[result["family"]].floor_m)
            profile = result["family"]
            family = FAMILIES[profile]
            window,pitch = family.window,family.pitch_m*style["pitch"]
            trim = family.trim
            retail = profile=="street_retail"
        else:
            result=classify(tags,maxx-minx,maxz-minz,height,vision["buildings"].get(fid),vision["prior"])
            profile=result["tag_only"] if tags_only else result["kit"]
            window,pitch,spacing=PROFILES[profile]
            seed = int(hashlib.sha256((VERSION+":"+fid).encode()).hexdigest()[:12],16)
            pitch *= .96 + .008*(seed%11)
            floors, level_source = floor_count(tags,height,spacing)
            style = dict(id=None,width=1.,height=1.,depth=1.,rhythm="even")
            base = float(survey.ground(center.x,center.y))-origin[1]
            common_top = top-.4
            trim = "Cornice" if profile!="modern" else ""
            retail = profile=="storefront"
        coords=np.asarray(poly.simplify(.06,preserve_topology=True).exterior.coords)
        doors=scenery.entrances.get(fid,[])
        walls=[]
        for edge,(a,b) in enumerate(zip(coords[:-1],coords[1:],strict=True)):
            length=np.linalg.norm(b-a)
            if length < 2.5 or grid.polygon.boundary.distance(Point(*(a+b)/2)) < .08:
                continue
            axis=(b-a)/length
            out=np.array([axis[1],-axis[0]])
            mid=(a+b)/2
            pts=a+np.linspace(.15,.85,5)[:,None]*(b-a)+out*.7
            adjoining=sum(any(ids[k]!=fid and polygons[k].contains(Point(*point))
                              for k in buildings.query(Point(*point))) for point in pts)>=3
            segment=LineString([a,b])
            measured=[d for d in doors if segment.distance(Point(*d.origin))<.2
                      and float(np.dot(d.normal,out))>.7]
            path=nearest_path(paths, Point(*(mid+2*out)))
            approach = (approach_on_wall(ends,vectors,a,b,axis,out,length)
                        if detailed and not adjoining and not measured else None)
            walls.append(dict(id=f"{fid}-{piece}-{edge}", a=a, b=b, length=length, axis=axis,
                              out=out, mid=mid, attached=adjoining, doors=measured,path=path,approach=approach))
        exposed=[wall for wall in walls if not wall["attached"]]
        if not exposed:
            continue
        frontage=min(exposed,key=lambda w:(not bool(w["doors"]),w["approach"] is None,
                                          w["path"]-min(w["length"],30)*.18,w["id"]))
        if detailed and floors>=2:
            # Ground stories need more clear height. Repeat one common datum around the building.
            floor_weights=np.r_[1.20 if retail or profile in {"classical_masonry","arched_masonry"} else 1.10,
                                np.ones(floors-1)]
            levels=base+(common_top-base)*np.r_[0,np.cumsum(floor_weights)]/floor_weights.sum()
        else:
            levels=np.linspace(base,common_top,floors+1)
        for wall in walls:
            direction=float(np.dot(wall["out"],frontage["out"]))
            role=("adjoining" if wall["attached"] else "front" if wall is frontage else
                  "rear" if direction<-.55 else "side")
            a,axis,out=wall["a"],wall["axis"],wall["out"]
            grade=float(survey.ground(*wall["mid"]))-origin[1]
            span=wall["length"]
            spacing, openness, depth, rhythm = (cadence(profile, role, style) if streetscape else
                                                (1.22 if role=="rear" else 1., 1., 1., style["rhythm"]))
            bays=max(1,min(28,round(span/(pitch*spacing))))
            entrance_axis = role=="front" and not wall["doors"]
            if detailed and entrance_axis and 3<=bays<=25 and bays%2==0:
                bays += 1
            divisions=np.linspace(0.,span,bays+1)
            if detailed and bays>=4 and span>=12 and profile!="service" and (not streetscape or rhythm=="paired"):
                # Pair openings between wider piers. Vary the rhythm by wall and keep it aligned vertically.
                wall_seed=int(hashlib.sha256(wall["id"].encode()).hexdigest()[:8],16)
                positions=np.arange(1,bays)
                ordinary=span/bays
                shifts=np.where((positions+(wall_seed%2))%2==0,-.13,.13)*min(ordinary,4.)
                if entrance_axis and bays%2:
                    shifts[positions==bays//2+1]=-shifts[positions==bays//2]
                divisions[1:-1]+=shifts
            width=span/bays
            inferred_entry = wall["approach"][0] if entrance_axis and wall["approach"] else None
            entry_bay = (int(np.searchsorted(divisions[1:],inferred_entry))
                         if inferred_entry is not None else bays//2)
            start=len(placements)
            rejected=0
            wall_start=a-horizontal_origin
            wall_end=wall["b"]-horizontal_origin
            if role!="adjoining":
                support=wall_surface(triangles,wall_start,wall_end)
                # Allow millimetres for triangulation and GLB float quantization.
                coverage=support.buffer(.005)
                for j in range(bays):
                    bay_width=divisions[j+1]-divisions[j]
                    fraction=station_fraction(j,bays,rhythm)
                    if detailed:
                        fraction=.5 if entrance_axis and j==bays//2 else .5+(fraction-.5)*.45
                    window_station=divisions[j]+fraction*bay_width
                    x0=a+axis*window_station
                    for row,y in enumerate((levels[:-1]+levels[1:])/2):
                        if y-grade<1.25 or y+1.15>common_top:
                            continue
                        if row==0 and any(np.linalg.norm(d.origin-x0)<1.65 for d in wall["doors"]):
                            continue
                        entry=row==0 and entrance_axis and j==entry_bay
                        if inferred_entry is not None and not entry and row==0 and abs(window_station-inferred_entry)<1.9:
                            continue
                        station=inferred_entry if entry and inferred_entry is not None else window_station
                        xy=a+axis*station+out*(.056 if catalog_data else .095)
                        chosen = family.side if catalog_data and role in ("side","rear") else window
                        if art_directed:
                            front, narrow, accent = COMPOSED_WINDOWS[profile]
                            chosen = narrow if role=="rear" or (role=="side" and span<10) else front
                            principal = j in {bays//2} or (not detailed and row==0)
                            if detailed and bays>=7:
                                principal |= j in {1,bays-2}
                            if role=="front" and principal and row<=1:
                                chosen = accent
                            if streetscape and (
                                role == "rear"
                                or role == "side" and profile in {"residential_bays","wood_residential","brick_residential"}
                            ):
                                chosen = family.side
                        module="Entry" if entry else "Storefront" if row==0 and role=="front" and retail else chosen
                        if entry:
                            y=float(survey.ground(*xy))-origin[1]+1.2
                        width_scale=float(min(1.25,max(.62,bay_width/2.9)))
                        height_scale=1.
                        if catalog_data:
                            w=min(fraction,1-fraction)*2*bay_width-.16
                            if entry and inferred_entry is not None:
                                w=min(w,station*2-.14,(span-station)*2-.14)
                            bounds=kit_bounds[module]
                            target_width = width_scale*style["width"]*(openness if module != "Entry" else 1.)
                            width_scale=float(min(target_width,w/np.ptp(bounds[:,0])))
                            height_scale=style["height"] if not entry else 1.
                        bounds=kit_bounds[module]*[1,height_scale,1]
                        protected = catalog_data and any(
                            abs(float(np.dot(d.origin-a, axis))-station)<width_scale*np.abs(bounds[:,0]).max()+.8
                            and y+bounds[0,1]<grade+2.8 for d in wall["doors"]
                        )
                        if protected or not covers_module(coverage,station,y,bounds,width_scale):
                            rejected+=1
                            continue
                        placements.append(dict(id=f"facade-{wall['id']}-{j}-{row}",kit=module,
                                               wall=wall["id"],feature=fid,xyz=[xy[0]-origin[0],float(y),xy[1]-origin[2]],
                                               along=axis.tolist(),widthScale=width_scale,
                                               **(dict(heightScale=height_scale,depthScale=style["depth"]*(depth if module!="Entry" else 1.))
                                                  if catalog_data else {}),
                                               **({"approachWay":wall["approach"][1]}
                                                  if entry and inferred_entry is not None else {})))
                    if trim and role in ("front","side") and not continuous_trim:
                        low,high=kit_bounds[trim]
                        station=(j+.5)*width
                        xy=a+axis*station+out*(.056 if catalog_data else .095)
                        trim_scale=(width-.04)/(high[0]-low[0])
                        eave=level_eave(support,station+low[0]*trim_scale,station+high[0]*trim_scale)
                        if eave is None:
                            rejected+=1
                            continue
                        y=eave-high[1]-.04
                        if not covers_module(coverage,station,y,kit_bounds[trim],trim_scale):
                            rejected+=1
                            continue
                        placements.append(dict(id=f"cornice-{wall['id']}-{j}",kit=trim,
                                               wall=wall["id"],feature=fid,
                                               xyz=[xy[0]-origin[0],float(y),xy[1]-origin[2]],
                                               along=axis.tolist(),widthScale=float(trim_scale)))
                if continuous_trim and trim and role in ("front", "side") and span >= 3:
                    low, high = kit_bounds[trim]
                    start_station, end_station = .12, span-.12
                    eave = level_eave(support, start_station, end_station)
                    if eave is not None:
                        # Tile the extrusion along a supported wall at one elevation.
                        runs = np.linspace(start_station, end_station, max(2, int(np.ceil(span/7))+1))
                        y = eave-high[1]-.06
                        for segment, (left, right) in enumerate(zip(runs[:-1], runs[1:])):
                            scale = (right-left)/(high[0]-low[0])
                            station = left-low[0]*scale
                            xy = a+axis*station+out*.056
                            if covers_module(coverage,station,y,kit_bounds[trim],scale):
                                placements.append(dict(id=f"cornice-{wall['id']}-{segment}",kit=trim,
                                                       wall=wall["id"],feature=fid,
                                                       xyz=[xy[0]-origin[0],y,xy[1]-origin[2]],
                                                       along=axis.tolist(),widthScale=scale))
                if art_directed:
                    grade_at = (lambda points: survey.ground(*points.T)-origin[1]) if detailed else None
                    add_composition_trim(placements,wall,role,profile,coverage,grade,levels,horizontal_origin,kit_bounds,
                                         ground_at=grade_at,inferred_entry=inferred_entry)
                for offset in (10,7,4):
                    eye=wall["mid"]+out*offset + axis*.75
                    eyept=Point(*eye)
                    if grid.polygon.buffer(-1).covers(eyept) and not any(
                            polygons[k].buffer(.5).covers(eyept)
                            for k in buildings.query(eyept.buffer(.5))):
                        anchors.append(dict(feature=fid,wall=wall["id"],role=role,mid=wall["mid"].tolist(),
                                            eye=eye.tolist(),along=axis.tolist(),length=float(span)))
                        break
            diagnostics.append(dict(id=wall["id"],feature=fid,tile=tile.key,role=role,
                                    length_m=round(float(span),3),floors=floors,floor_source=level_source,
                                    grade_m=round(float(grade+origin[1]),3), roof_m=round(float(top+origin[1]),3),
                                    profile=profile,classifier=result,modules=len(placements)-start,
                                    rejected_by_wall_support=rejected,
                                    assembly_edge_m=[wall_start.tolist(),wall_end.tolist()],
                                    mapped_door_nodes=[d.node for d in wall["doors"]],
                                    window_evidence="procedural", doorway_evidence="mapped where node exists",
                                    **(dict(layout=style["id"],facade_material_prior=family.material)
                                       if catalog_data else {})))
    return placements, anchors, diagnostics
