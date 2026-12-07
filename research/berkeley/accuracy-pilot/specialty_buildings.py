"""Photo-free specialty meshes built from existing footprints and surveyed elevations."""

from collections import defaultdict
import math

import numpy as np
import shapely
from shapely import Polygon, Point, box
from shapely.affinity import translate
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from worldblox.architectural_facade import WallFrame, panel, returns
from worldblox.architectural_materials import metric_uv
from worldblox.experiment import mesh_heights
from worldblox.export import linear_colors, split_corner_colors
from worldblox.roof_composition import make_roof_shell
from worldblox.terrain_fit import raster_centers


def _solid(polygon, bottom, top):
    return make_roof_shell([(polygon, np.zeros(2), top)], bottom)


def _paint(mesh, rgb, name, *, metallic=0.0, roughness=.75):
    mesh.visual = TextureVisuals(material=PBRMaterial(
        name=name, baseColorFactor=(*rgb, 255), metallicFactor=metallic,
        roughnessFactor=roughness, doubleSided=True,
    ))
    return mesh


def _combined(meshes):
    return trimesh.util.concatenate([mesh for mesh in meshes if mesh is not None and len(mesh.faces)])


def _face_palette(mesh, colors):
    return split_corner_colors(mesh, linear_colors(colors)[:,None,:])


def _bar(a, b, diameter):
    length = float(np.linalg.norm(np.asarray(b) - a))
    if length < .012:
        return None
    return trimesh.creation.cylinder(radius=diameter/2, segment=np.array([a, b]), sections=6)


def _outline(poly):
    return np.asarray(shapely.orient_polygons(poly).exterior.coords)[:-1]


def _faces(poly):
    corners = _outline(poly)
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        yield WallFrame.from_edge(a, b)


def _arch(x, bottom, top, width):
    r = width / 2
    angles = np.linspace(0, np.pi, 13)
    crown = np.column_stack((x + r*np.cos(angles), top-r+r*np.sin(angles)))
    return Polygon(np.vstack(([[x-r,bottom], [x+r,bottom]], crown)))


def _pyramid(poly, base, peak):
    rim = _outline(poly)
    center = np.asarray(poly.centroid.coords[0])
    tips = np.column_stack((rim[:,0], np.full(len(rim),base), rim[:,1]))
    end = len(tips)
    vertices = np.vstack((tips, [center[0],peak,center[1]], [center[0],base,center[1]]))
    faces = []
    for i in range(end):
        j = (i + 1) % end
        faces.extend(((j,i,end),(i,j,end+1)))
    mesh = trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    mesh.fix_normals()
    return mesh


def _tower_profile(poly, plinth, host, tags, datum):
    bottom, old_peak = host.bounds[:,1]
    try:
        mapped_height = float(tags.get("height", "").removesuffix(" m"))
    except (ValueError, AttributeError):
        mapped_height = math.nan
    if not 12 <= mapped_height <= 165:
        return None
    if poly.interiors or poly.convex_hull.area / poly.area > 1.05:
        return None
    if not bottom-1 <= datum <= bottom+3.5:
        return None
    span = math.sqrt(poly.area)
    peak = datum + mapped_height
    roof_base = old_peak - span*.56
    rise = peak-roof_base
    if not (1.1*span < rise < 4.3*span and roof_base-bottom>span*4.0):
        return None
    belfry_bottom = roof_base-span*1.34
    belfry_top = roof_base-.45
    pedestal_top = datum+min(2.5,span*.34)
    regions = [(poly,np.zeros(2),belfry_bottom+.02)]
    if plinth is not None:
        regions.append((plinth.difference(poly),np.zeros(2),pedestal_top))
    shaft = make_roof_shell(regions,bottom)
    if shaft is None:
        return None
    structure = [shaft, _solid(poly,belfry_top-.03,roof_base+.02)]
    dark, rails, faces, hands, moulding = [],[],[],[],[]
    facade = []
    clock_height = belfry_bottom-span*.65
    clock_tag = tags.get("amenity")=="clock" and tags.get("display")=="analog"
    max_length = max(wall.length for wall in _faces(poly))

    for wall in _faces(poly):
        bounds = box(0,belfry_bottom,wall.length,belfry_top)
        if wall.length < max_length*.53:
            facade.append(panel(wall,bounds,0.0,"granite"))
            continue
        mid = wall.length/2
        mouth = _arch(mid,belfry_bottom+.63,belfry_top-.53,wall.length*.59)
        facade.append(panel(wall,bounds.difference(mouth),0.0,"granite"))
        facade.append(returns(wall,mouth.exterior.coords,0.,-.58,"granite"))
        dark.append(panel(wall,mouth,-.582,"metal"))
        for at in (-.15,0.,.15):
            x = mid+wall.length*at
            rails.append(_bar(*wall.position([(x,belfry_bottom+.65),(x,belfry_bottom+1.65)],-.30),.045))
        for height in (belfry_bottom+.66,belfry_bottom+1.64):
            xs = [mid-wall.length*.295,mid+wall.length*.295]
            rails.append(_bar(*wall.position([(xs[0],height),(xs[1],height)],-.30),.075))
        sill = box(mid-wall.length*.34,belfry_bottom+.43,mid+wall.length*.34,belfry_bottom+.65)
        moulding.append(panel(wall,sill,.12,"granite"))
        for y in (belfry_bottom-1.15,belfry_bottom-.62,roof_base-.36):
            moulding.append(panel(wall,box(0,y-.10,wall.length,y+.10),.14,"granite"))
        if clock_tag:
            radius = min(wall.length*.218,1.4)
            dial = Point(mid,clock_height)
            dark.append(panel(wall,dial.buffer(radius+.085,quad_segs=12),.073,"metal"))
            faces.append(panel(wall,dial.buffer(radius,quad_segs=12),.081,"stone"))
            for i in range(12):
                ang = i*np.pi/6
                ray = np.array([np.sin(ang),np.cos(ang)])
                ticks = np.array([mid,clock_height])+radius*np.array([[.80],[.95]])*ray
                hands.append(_bar(*wall.position(ticks,.113),.067 if i%3==0 else .045))
            for radius_fraction,angle in ((.56,-1.02),(.82,1.05)):
                hand_end = np.array([mid,clock_height])+radius*radius_fraction*np.array([np.sin(angle),np.cos(angle)])
                hands.append(_bar(*wall.position([(mid,clock_height),hand_end],.128),.077))

    roof = _pyramid(poly,roof_base,peak)
    if not roof.is_volume:
        return None
    pieces = {
        "building":metric_uv(_combined(structure),"cut_stone"),
        "belfry":metric_uv(_combined(facade),"cut_stone"),
        "spire":metric_uv(roof,"granite"),
        "cornices":metric_uv(_combined(moulding),"granite"),
        "reveal":_paint(_combined(dark),(57,55,48),"belfry-interior"),
        "ironwork":_paint(_combined([*hands,*rails]),(44,44,37),"painted-bronze",metallic=.27),
    }
    if faces:
        pieces["clock"] = _paint(_combined(faces),(221,209,182),"clock-dial")
    return pieces, dict(
        original_peak_m=float(old_peak), modeled_peak_m=float(peak),
        datum_m=float(datum), mapped_height_m=mapped_height,
        inferred_spire_rise_m=float(rise), plinth_height_m=float(pedestal_top-bottom) if plinth else None,
        clock_faces=len(faces), classification="mapped bell tower",
    )


def _solid_shell_mesh(scene, node):
    tf,key = scene.graph[node]
    return scene.geometry[key].copy().apply_transform(tf)


def _install(scene, old_nodes, parts):
    lead = old_nodes[0]
    for node in old_nodes:
        _,key = scene.graph[node]
        scene.graph.transforms.remove_node(node)
        if key not in [scene.graph[n][1] for n in scene.graph.nodes_geometry]:
            scene.delete_geometry(key)
    prefix = lead.removesuffix("_building")
    for name,mesh in parts.items():
        if mesh is None or not len(mesh.faces):
            continue
        specific = f"{prefix}_{name}"
        # Explicit normals hold up at the seat risers, and smoothed UVs keep curved skins distinct.
        scene.add_geometry(mesh,node_name=specific,geom_name=specific)


def _circle_from_high_rim(poly, survey, origin):
    rim = _outline(poly)
    world = rim+origin[[0,2]]
    heights = survey.ground(*world.T)
    if len(rim)<14 or not np.isfinite(heights).all() or np.ptp(heights)<4.0:
        return None
    high = rim[heights >= np.quantile(heights,.53)]
    anchor = high.mean(axis=0)
    local = high-anchor
    relative = np.linalg.lstsq(np.column_stack((local*2,np.ones(len(local)))),(local**2).sum(1),rcond=None)[0][:2]
    center = anchor+relative
    radii = np.linalg.norm(high-center,axis=1)
    if not 12 < np.median(radii) < 160 or np.std(radii) > np.median(radii)*.065:
        return None
    return center


def _ground_triangles(scene, polygon):
    candidates = []
    for node in scene.graph.nodes_geometry:
        if not node.endswith("_ground"):
            continue
        tf,key = scene.graph[node]
        m = scene.geometry[key]
        corners = trimesh.transform_points(trimesh.bounds.corners(m.bounds),tf)
        low,high = corners[:,[0,2]].min(0),corners[:,[0,2]].max(0)
        if not polygon.intersects(box(*low,*high)):
            continue
        world = trimesh.transform_points(m.vertices,tf)[m.faces]
        normals = np.cross(world[:,1]-world[:,0],world[:,2]-world[:,0])
        candidates.extend(world[(normals[:,1]>.05)])
    return np.asarray(candidates)


def _ground_envelope(terrain):
    ground_xy = terrain[:,:,[0,2]]
    ground_plan = shapely.polygons(ground_xy)
    ground_index = shapely.STRtree(ground_plan)
    ground_planes = np.linalg.solve(np.concatenate((ground_xy,np.ones((*ground_xy.shape[:2],1))),axis=2),
                                   terrain[:,:,1,None])[:,:,0]

    def maximum(polygon):
        hit = ground_index.query(polygon,predicate="intersects")
        overlaps = shapely.intersection(ground_plan[hit],polygon)
        vertices = [shapely.get_coordinates(geom) for geom in overlaps]
        return max((np.max(xy@ground_planes[i,:2]+ground_planes[i,2])
                    for i,xy in zip(hit,vertices) if len(xy)),default=-np.inf)

    return maximum


def _terraced_theatre(poly, host, survey, origin, terrain):
    if survey is None or not 500 < poly.area < 14000 or poly.interiors:
        return None
    center = _circle_from_high_rim(poly,survey,origin)
    if center is None:
        return None
    xy = raster_centers(poly.bounds,.76,(.18,.29))
    xy = xy[shapely.contains_xy(poly,*xy.T)]
    elevation = survey.ground(*(xy+origin[[0,2]]).T)-origin[1]
    radius = np.linalg.norm(xy-center,axis=1)
    # Upper tree returns are excluded; the ground observations define the bowl rise.
    good = np.isfinite(elevation)
    if good.sum()<90 or np.corrcoef(radius[good],elevation[good])[0,1]<.74:
        return None
    samples = np.floor(radius/.90).astype(int)
    keys = np.unique(samples)
    radii = np.linalg.norm(_outline(poly)-center,axis=1)
    start = int(np.floor(Point(center).distance(poly)/.90))
    stop = int(np.ceil(radii.max()/.90))+1
    bands = np.arange(start,stop)
    level = np.array([np.quantile(elevation[(samples==k)&good],.62)
                      if ((samples==k)&good).any() else np.nan for k in keys])
    covered = np.isfinite(level)
    if covered.sum()<12:
        return None
    levels = np.maximum.accumulate(np.interp(bands,keys[covered],level[covered]))
    if np.ptp(levels)<4 or np.max(np.diff(levels))>1.75:
        return None
    levels += .085
    if len(terrain)==0:
        return None
    terrain_top = _ground_envelope(terrain)
    lower_edge = None
    parts = []
    adjusted = []
    for band, y in zip(bands,levels,strict=True):
        upper_edge = Point(center).buffer((band+1)*.90,quad_segs=32)
        ring = poly.intersection(upper_edge)
        if lower_edge is not None:
            ring = ring.difference(lower_edge)
        lower_edge = upper_edge
        # A floor below an intersecting terrain triangle would look grassy and collide twice.
        # Solve the exact visible plane over each clipped triangle, including tile-edge vertices.
        top = terrain_top(ring)
        cap = max(y,top+.035,adjusted[-1] if adjusted else y)
        adjusted.append(cap)
        parts.extend((component,np.zeros(2),float(cap))
                     for component in shapely.get_parts(ring) if component.area>.00001)
    if np.ptp(adjusted)<3.7 or np.max(np.diff(adjusted))>1.85 or np.max(np.asarray(adjusted)-levels)>2.7:
        return None
    foundation = min(host.bounds[0,1],float(levels.min()-.38))
    mesh = make_roof_shell(parts,foundation)
    if mesh is None:
        return None
    coverage = shapely.union_all([geometry for geometry,_,_ in parts]).area/poly.area
    if coverage < .9997:
        return None
    # A distinct lighter tread against a darker riser makes the seating readable from above.
    top = mesh.face_normals[:,1] > .25
    colors = np.tile([136,130,115,255],(len(mesh.faces),1)).astype(np.uint8)
    colors[top] = (180,172,149,255)

    test = raster_centers(poly.bounds,1.08,(.56,.66))
    test = test[shapely.contains_xy(poly,*test.T)]
    actual = survey.reference_ground(*(test+origin[[0,2]]).T)-origin[1]
    a = mesh_heights(host,test)
    b = mesh_heights(mesh,test)
    keep = np.isfinite(actual)&np.isfinite(a)&np.isfinite(b)
    if keep.sum()<70 or np.mean(keep)<.94:
        return None
    before,after = (float(np.quantile(np.abs(result[keep]-actual[keep]),.90)) for result in (a,b))
    if after>=before*.75:
        return None
    return {"building":_face_palette(mesh,colors)},dict(
        classification="survey-supported open-air theatre",
        inferred_treads=int(np.count_nonzero(np.diff(adjusted)>.09)+1),
        independent_ground_samples=int(keep.sum()),
        original_ground_p90_m=before, terraced_ground_p90_m=after,
        footprint_coverage=float(coverage),
        minimum_clearance_over_exported_terrain_m=.035,
    )


def _stage_deck(poly,host,ground_top,floor,low_share,origin):
    if not np.isfinite(ground_top) or ground_top-floor>1.4:
        return None
    elevation=max(ground_top+.025,floor+.09)
    if not 4.0<host.bounds[1,1]-elevation<23.0:
        return None
    surface = _solid(poly,min(host.bounds[0,1],elevation-.25),elevation)
    if surface is None:
        return None
    return {"building":metric_uv(surface,"concrete",facade_detail=True)},dict(
        classification="LiDAR-supported open-air stage deck",
        recent_returns_within_1p1m_of_grade=float(low_share),
        stage_elevation_m=float(elevation+origin[1]),
    )


def _stage_backdrop(poly,host,decks):
    front = []
    for wall in _faces(poly):
        if wall.length<4:
            continue
        # Select the side looking into the deck and avoid decorating enclosing side walls.
        center = wall.start + wall.along*wall.length*.5
        if not any(deck.buffer(.20).covers(Point(*(center+wall.outward*.08))) for deck in decks):
            continue
        count=max(2,round(wall.length/3.05))
        x = (np.arange(count)+.5)*wall.length/count
        inner = wall.position(np.column_stack((x,np.zeros(count))),-.21)[:,[0,2]]
        y = mesh_heights(host,inner)
        for station,height in zip(x,y,strict=True):
            if not np.isfinite(height):
                continue
            lower = max(host.bounds[0,1]+.5,height-11.7)
            upper = height-.48
            if upper-lower<3.8:
                continue
            for width,start,end,depth in ((.36,lower,upper,.11),(.57,lower,lower+.30,.18),
                                         (.61,upper-.34,upper,.18)):
                shape = box(station-width/2,start,station+width/2,end)
                front.extend((panel(wall,shape,depth,"cut_stone"),
                              returns(wall,shape.exterior.coords,depth,0.,"cut_stone")))
    if not front:
        return None
    return {"building":metric_uv(host,"cut_stone",facade_detail=True),
            "pilasters":metric_uv(_combined(front),"granite",facade_detail=True)},dict(
        classification="LiDAR-supported theatre stage backdrop",
        surveyed_skin_preserved=True,
        inferred_facade_parts=len(front),
    )


def _dome_skin(poly,host,astronomy):
    if poly.interiors or poly.area<8 or poly.convex_hull.area/poly.area>1.06:
        return None
    rim = _outline(poly)
    center = np.asarray(poly.centroid.coords[0])
    vertices = host.triangles
    roof = host.face_normals[:,1]>.11
    if len(rim)<10 or roof.sum()<12:
        return None
    bounds = vertices[roof].reshape(-1,3)
    eave, peak = bounds[:,1].min(),bounds[:,1].max()
    if not .45 < peak-eave < math.sqrt(poly.area):
        return None
    shell_color = (175,180,186) if astronomy else (91,129,112)
    colors = np.where(roof[:,None],[*shell_color,255],[184,172,149,255]).astype(np.uint8)
    ribs = []
    for direction in rim[::max(1,len(rim)//12)]:
        xy = center+np.linspace(.15,.97,7)[:,None]*(direction-center)
        heights = mesh_heights(host,xy)
        ring = np.column_stack((xy[:,0],heights+.031,xy[:,1]))
        if np.isfinite(ring).all():
            ribs.extend(_bar(a,b,.048 if astronomy else .064) for a,b in zip(ring[:-1],ring[1:]))
    if not ribs:
        return None
    return {"building":_face_palette(host,colors),"seams":_paint(_combined(ribs),tuple(max(v-19,0) for v in shell_color),"standing-roof-seams",
                                           metallic=.35,roughness=.56)},dict(
        classification="mapped observatory dome" if astronomy else "mapped rooftop dome",
        surveyed_skin_preserved=True, inferred_seam_segments=len(ribs),
    )


def _greenhouse_skin(poly,host,survey,origin):
    if survey is None or poly.interiors or poly.area<28 or len(_outline(poly))>10:
        return None
    frame = []
    for wall in _faces(poly):
        if wall.length<1.65:
            continue
        count=max(2,round(wall.length/1.43))
        step = np.linspace(.04,wall.length-.04,count+1)
        inside = wall.position(np.column_stack((step,np.zeros(len(step)))),-.17)[:,[0,2]]
        roof = mesh_heights(host,inside)
        ground = survey.ground(*(inside+origin[[0,2]]).T)-origin[1]
        if not np.isfinite(roof).all() or np.any(roof-ground<1.6):
            continue
        for x, y, top in zip(step,ground,roof,strict=True):
            frame.append(_bar(*wall.position([(x,y+.18),(x,top-.025)],.027),.073))
        for xs,high in zip(zip(step[:-1],step[1:]),zip(roof[:-1],roof[1:])):
            frame.append(_bar(*wall.position([(xs[0],high[0]-.10),(xs[1],high[1]-.10)],.029),.084))
    if len(frame)<8:
        return None
    roof = host.face_normals[:,1]>.37
    # Roblox's portable local preview uses opaque geometry. The gridded panes use a
    # satin color prior so the structure reads as a greenhouse without implying interiors.
    colors = np.where(roof[:,None],[170,193,187,255],[100,140,127,255]).astype(np.uint8)
    return {"building":_face_palette(host,colors),"mullions":_paint(_combined(frame),(190,201,185),"greenhouse-mullions",metallic=.30)},dict(
        classification="mapped greenhouse", surveyed_skin_preserved=True, inferred_frame_segments=len(frame),
    )


def refine_specialty_buildings(scene, features, origin, *, survey=None):
    """Replace supported specialty features without changing the rest of the scene."""
    planar = np.asarray(origin)[[0,2]]
    footprints = {fid:(translate(poly,-planar[0],-planar[1]),tags) for fid,poly,tags in features}
    index = defaultdict(list)
    for node in scene.graph.nodes_geometry:
        if node.endswith("_building"):
            index[node[8:].rsplit("_",4)[0]].append(node)
    excluded, edits, bowls = set(), [], []
    for fid, (poly,tags) in sorted(footprints.items()):
        key = fid.replace(":","_")
        nodes = index[key]
        if len(nodes)!=1 or fid in excluded:
            continue
        if fid.split(":")[0]=="w24024509" or tags.get("name")=="South Hall":
            continue
        tag = tags.get("building")
        is_tower = (tag=="bell_tower" or tags.get("tower:type")=="bell_tower") and tags.get("roof:shape")=="pyramidal"
        is_dome = tags.get("building:part")=="dome" and tags.get("roof:shape")=="dome"
        is_bowl = tag=="theatre" and tags.get("amenity")=="theatre" and not tags.get("building:part")
        if not (is_tower or is_dome or is_bowl or tag=="greenhouse"):
            continue
        host = _solid_shell_mesh(scene,nodes[0])
        # Refuse clipped source shells. A new landmark must honor the frozen selection.
        if not np.allclose(host.bounds[:,[0,2]].reshape(-1),poly.bounds,atol=.27,rtol=0):
            continue
        removed = [fid]
        original_peak = float(host.bounds[1,1]+origin[1])
        if is_tower:
            options = [(other,Polygon(outer.exterior)) for other,(outer,meta) in footprints.items()
                       if other not in excluded and other!=fid and meta.get("building")==tag
                       and len(index[other.replace(":","_")])==1
                       and any(Polygon(ring).symmetric_difference(poly).area < poly.area*.035
                               for ring in outer.interiors)]
            ring_id, plinth = options[0] if len(options)==1 else (None,None)
            datum = host.bounds[0,1]+.35
            if survey is not None:
                rim = _outline(poly)+planar
                values = survey.ground(*rim.T)
                if np.isfinite(values).all():
                    datum = float(np.median(values))-origin[1]
            selected = _tower_profile(poly,plinth,host,tags,datum)
            if selected is not None and ring_id is not None:
                nodes = nodes+index[ring_id.replace(":","_")]
                removed.append(ring_id)
            if selected is not None:
                for field in ("original_peak_m","modeled_peak_m","datum_m"):
                    selected[1][field] += float(origin[1])
        elif is_dome:
            selected = _dome_skin(poly,host,tags.get("man_made")=="telescope")
        elif is_bowl:
            terrain = _ground_triangles(scene,poly)
            selected = _terraced_theatre(poly,host,survey,np.asarray(origin),terrain)
        else:
            selected = _greenhouse_skin(poly,host,survey,np.asarray(origin))
        if selected is None:
            continue
        parts,receipt = selected
        _install(scene,nodes,parts)
        excluded.update(removed)
        if is_bowl:
            bowls.append(poly)
        edits.append(dict(feature=fid,name=tags.get("name"),removed_feature_shells=removed,
                          original_surface_maximum_m=original_peak,
                          replacement_meshes=len(parts),**receipt))
    stage_candidates, decks = [], []
    for fid,(poly,tags) in sorted(footprints.items()):
        nodes = index[fid.replace(":","_")]
        if (fid in excluded or len(nodes)!=1 or tags.get("building")!="theatre"
                or not tags.get("building:part") or poly.area<100
                or not any(bowl.distance(poly)<.08 for bowl in bowls)):
            continue
        xy = raster_centers(poly.bounds,.76,(.35,.75))
        xy = xy[shapely.contains_xy(poly,*xy.T)]+planar
        ground = survey.ground(*xy.T)-origin[1]
        surface = survey.surface(*xy.T)-origin[1]
        good = np.isfinite(ground)&np.isfinite(surface)
        if good.sum()<60:
            continue
        host = _solid_shell_mesh(scene,nodes[0])
        height = surface[good]-ground[good]
        share = np.mean(np.abs(height)<1.1)
        if share>=.79:
            terrain = _ground_triangles(scene,poly)
            if len(terrain)==0:
                continue
            selected = _stage_deck(poly,host,_ground_envelope(terrain)(poly),np.median(ground[good]),share,origin)
            if selected is not None:
                decks.append(poly)
                _install(scene,nodes,selected[0])
                excluded.add(fid)
                edits.append(dict(feature=fid,name=tags.get("name"),replacement_meshes=1,**selected[1]))
        elif np.mean(height>6.7)>=.59:
            stage_candidates.append((fid,poly,tags,nodes,host))
    for fid,poly,tags,nodes,host in stage_candidates:
        selected = _stage_backdrop(poly,host,decks)
        if selected is None:
            continue
        _install(scene,nodes,selected[0])
        excluded.add(fid)
        edits.append(dict(feature=fid,name=tags.get("name"),replacement_meshes=2,**selected[1]))
    return {"excluded_features":sorted(excluded),"edits":edits}
