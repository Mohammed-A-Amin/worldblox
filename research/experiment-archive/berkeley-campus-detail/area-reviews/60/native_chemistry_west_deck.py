"""Replay the surveyed Gilman-facing Chemistry Plaza terrace and its mapped south stairs."""

from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import nearest_points, substring, unary_union
import trimesh

from benchmark_native import children_by_name, geometry_columns
from chemistry_plaza_controls import HERE, OSM, scene_map
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

FEATURE, STAIR = 'w1248812995', 430889514
PREFIX = 'r02_c06_chemistry_west_plaza_'
SCALE = .28
ORIGIN = np.array([783.0683062573597,57.,405.1282866519269])
START = np.array([940.6849988214329,277.85140821259546])
AXIS = np.array([.27508368479826756,.9614202860132541])
OUT = np.array([.9614202860132541,-.27508368479826756])
GRADE = 106.64
STEP_PROFILES = ((3.05,6.92,106.64,104.55,14,.20,2.37),
                 (14.84,19.76,104.55,101.96,17,1.68,.89),
                 (21.65,22.81,101.96,101.27,5,.83,.87))
COLORS = {'paving': (183,173,157,255),'stone':(203,196,179,255),'soil':(84,71,53,255)}


def plan_world(station,depth):
    return START+np.asarray(station)[...,None]*AXIS+np.asarray(depth)[...,None]*OUT


def stair_strip(line, start, end, left, right):
    walk = substring(line,start,end)
    return walk.buffer(left,single_sided=True,join_style=2).union(walk.buffer(-right,single_sided=True,join_style=2))


def volume(shape, top, thickness, tone):
    solids = []
    for part in getattr(shape,'geoms',(shape,)):
        if part.geom_type!='Polygon' or part.area<.001:
            continue
        raw = trimesh.creation.extrude_polygon(part,thickness,engine='earcut')
        raw.apply_transform([[1,0,0,0],[0,0,1,top-thickness],[0,1,0,0],[0,0,0,1]])
        raw.visual = trimesh.visual.ColorVisuals(mesh=raw,vertex_colors=np.tile(COLORS[tone],(len(raw.vertices),1)))
        if not raw.is_volume:
            raise ValueError('A Chemistry Plaza surface lacks closed native volume')
        solids.append(raw)
    if not solids:
        raise ValueError('A Chemistry Plaza surface has empty ground support')
    return trimesh.util.concatenate(solids)


def terrace_geometry():
    grid, polygon, paths = scene_map()
    if not polygon.is_valid or not 3500.<polygon.area<3501.:
        raise ValueError('Layer-1 Chemistry Plaza footprint changed')
    way = LineString(paths[STAIR])
    clip = Polygon(plan_world([-5,53,53,-5],[-.4,-.4,23.35,23.35]))
    deck = polygon.intersection(clip)
    # The recorded wing ends within the same upper landing as the stair. Keep this short
    # connecting apron over its survey-supported top and free of the layer -1 route.
    start_edge = way.interpolate(0)
    on_deck, _ = nearest_points(deck,start_edge)
    if not .5<on_deck.distance(start_edge)<.95:
        raise ValueError('Mapped Chemistry Plaza stair and upper apron differ from the validated setup')
    extended = LineString([on_deck.coords[0],*list(way.coords)])
    approach = stair_strip(extended,max(0,on_deck.distance(start_edge)-.85),on_deck.distance(start_edge)+.45,.24,2.37)
    upper = stair_strip(way,0,STEP_PROFILES[0][0],.20,2.37)
    deck = unary_union([deck,approach,upper])
    # Preserve all mapped enclosed footprints. Cupola is a raised object and keeps its original volume.
    record = json.loads(OSM.read_bytes())['elements']
    source_nodes = {r['id']:r for r in record if r['type']=='node'}
    buildings = []
    for b in record:
        if b['type']!='way' or not b.get('tags',{}).get('building') or b['id']==1248812994:
            continue
        if b['nodes'][0]!=b['nodes'][-1] or len(b['nodes'])<4:
            continue
        shape = Polygon([grid.project(source_nodes[n]['lon'],source_nodes[n]['lat']) for n in b['nodes']])
        if shape.is_valid and shape.intersects(deck):
            buildings.append(shape)
    deck = deck.difference(unary_union(buildings))
    areas = {'elevated_paving':(volume(deck,GRADE,.24,'paving'),True)}

    for number,(start,end,high,low,count,left,right) in enumerate(STEP_PROFILES,1):
        cut,levels = np.linspace(start,end,count+1),np.linspace(high,low,count+1)[1:]
        for tread,(a,b,top) in enumerate(zip(cut[:-1],cut[1:],levels,strict=True),1):
            patch = stair_strip(way,a,b,left,right)
            areas[f'south_flight_{number}_tread_{tread:02}'] = (volume(patch,top,.24,'stone'),True)
    areas['upper_switchback_landing'] = (volume(stair_strip(way,6.92,14.84,.50,1.83),104.55,.25,'paving'),True)
    areas['lower_landing'] = (volume(stair_strip(way,19.76,21.65,.83,.87),101.96,.25,'paving'),True)
    lower_approach = volume(stair_strip(way,22.81,way.length,.83,.87),101.10,.22,'paving')
    # The observed bottom apron slopes to the existing road instead of adding more treads.
    vd = np.asarray(way.coords[-1])-np.asarray(way.coords[-2])
    vd /= np.linalg.norm(vd)
    foot = np.asarray(way.coords[-1])
    progress = np.clip(((foot-lower_approach.vertices[:,[0,2]])@vd)/(way.length-22.81),0,1)
    lower_approach.vertices[:,1] += progress*.17
    areas['lower_approach'] = (lower_approach,True)

    planter_center = LineString(plan_world([14.27,42.95],[2.27,2.53]))
    curb = planter_center.buffer(.067,cap_style=2).intersection(deck)
    face_near = plan_world([14.27,42.95],[.97,.97])
    ends = [LineString([q,t]).buffer(.067,cap_style=2) for q,t in zip(face_near,planter_center.coords,strict=True)]
    curb = curb.union(unary_union(ends).intersection(deck))
    areas['gilman_planter_concrete_outline'] = (volume(curb,107.12,107.12-GRADE+.015,'stone'),False)
    if any(not mesh.is_volume for mesh,_ in areas.values()):
        raise ValueError('Chemistry west plaza native input contains an open solid')
    return areas,deck,way


def mesh_from_corners(tri):
    return trimesh.Trimesh(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3),process=False)


def local_walkable(metadata,arrays):
    current=[]
    for row in metadata['meshes']:
        name=row['node'].removeprefix('Collision-')
        if row.get('walkable') and name.startswith(('r02_c06_','r02_c07_','r01_c06_','r01_c07_')) and 'building' not in name:
            raw=_native_blob(arrays[row['key']])
            current.append(ORIGIN+(geometry_columns(row,raw)[0]+row['center'])*SCALE)
    return mesh_from_corners(np.concatenate(current))


def grade(upper,old,deck,stairs):
    measured = json.loads((HERE/'chemistry-plaza-path-controls.json').read_bytes())
    primary = measured['CA_AlamedaCo_3_2021'][str(STAIR)]
    expected = np.array([max(modes,key=lambda m:m[0])[1] for _,_,modes in primary if modes])
    coords = np.array([xy for _,xy,modes in primary if modes])
    before = mesh_heights(old,coords)
    installed = trimesh.util.concatenate([old,upper])
    after = mesh_heights(installed,coords)
    if not np.isfinite(after).all() or np.mean(abs(after-expected))>.21:
        raise ValueError(f'Chemistry west stair disagrees with selected surveyed height modes: {np.mean(abs(after-expected)):.3f}m')
    pts=np.array([stairs.interpolate(s).coords[0] for s in np.linspace(0,stairs.length,230)])
    step_y=mesh_heights(installed,pts)
    connection_jump=float(max(abs(step_y[0]-GRADE),abs(step_y[-1]-before[-1])))
    if not np.isfinite(step_y).all() or np.max(abs(np.diff(step_y)))>.24 or connection_jump>.12:
        raise ValueError('Chemistry west stair failed its packed landing or tread check')
    with np.load(HERE/'CA_AlamedaCo_3_2021-chemistry-plaza.npz') as data:
        raw=data['poly']
    import shapely
    chosen=(abs(raw[:,2]-GRADE)<.14)&shapely.contains_xy(deck,raw[:,0],raw[:,1])
    pla=raw[chosen]
    if len(pla)<1000:
        raise ValueError('Chemistry west deck has insufficient survey support')
    p90=float(np.quantile(abs(pla[:,2]-GRADE),.9))
    return {'stair_samples':len(after),'stair_mae_before_m':float(np.mean(abs(before-expected))),
            'stair_mae_after_m':float(np.mean(abs(after-expected))),'route_probe_count':len(step_y),
            'max_step_change_m':float(np.max(abs(np.diff(step_y)))),'top_or_bottom_seam_m':connection_jump,
            'deck_surface_cells':len(np.unique(np.floor(pla[:,:2]),axis=0)),
            'deck_selected_survey_points':len(pla),'deck_selected_height_p90_m':p90,'deck_scope_m2':deck.area}


def replay_chemistry_west_deck(place,manifest):
    place = Path(place)
    if manifest['meters_per_stud']!=SCALE or not np.array_equal(manifest['assembled_origin_east_up_south_m'],ORIGIN):
        raise ValueError('Chemistry Plaza assembly frame changed')
    mesh,deck,stairs = terrace_geometry()
    source_sha=checksum(place)
    conversion=place.with_name('conversion.json'); prior=conversion.read_bytes()
    tree=ET.parse(place)
    storage=children_by_name(tree.getroot())['ReplicatedStorage']
    payload=children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value=_value(payload['manifest']); meta=json.loads(value.text)
    if meta['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**meta} or any(r['node'].startswith(PREFIX) for r in meta['meshes']):
        raise ValueError('Chemistry west plaza place, sidecar, or patch scope differs')
    arrays=children_by_name(payload['Geometry']); old=local_walkable(meta,arrays)
    _,_,staged_geometry,staged_images,staged=preview_document('Chemistry west plaza',SCALE)
    for name,(body,walkable) in mesh.items():
        # Rebase survey-space XYZ exactly once when writing native payload coordinates.
        pack_node(np.eye(4),body,{'vertex_colors':body.visual.vertex_colors},-ORIGIN,SCALE,
                  staged_geometry,staged_images,staged,PREFIX+name,None)
    raw=children_by_name(staged_geometry); grouped={}; decoded=[]
    for row in staged['meshes']:
        key=f"{row['node']}_{row['chunk']}"; blob=_native_blob(raw[row['key']]); name=row['node'].removeprefix(PREFIX)
        row={**row,'key':key,'walkable':mesh[name][1]}
        if key in arrays or row['maps']:
            raise ValueError('Chemistry Plaza would add a duplicate native key or texture')
        _verify_mesh(row,blob,meta)
        if row['walkable']:
            decoded.append(ORIGIN+(geometry_columns(row,blob)[0]+row['center'])*SCALE)
        grouped[row['node']]=grouped.get(row['node'],0)+row['faces']
        put_bytes(payload['Geometry'],key,blob)
        meta['meshes'].append(row)
    report=grade(mesh_from_corners(np.concatenate(decoded)),old,deck,stairs)
    meta['triangles']+=sum(grouped.values())
    value.text=json.dumps(meta,separators=(',',':'),allow_nan=False)
    result=_publish(place,tree,meta,conversion,prior)
    return {'feature':FEATURE,'mapped_south_stair':'w430889514','input_place_sha256':source_sha,'place_sha256':result,
            'scope':'Gilman-facing west arm, southern stair and central long concrete planter only',
            'mesh_triangles':grouped,'geometry_grade':report,'walkable':True,
            'estimated':'Hidden slab thickness, individual treads between survey samples, exact side widths and color.',
            'sources':['https://www.openstreetmap.org/way/1248812995','https://www.openstreetmap.org/way/430889514',
                       'https://chemistry.berkeley.edu/sites/default/files/bm-who-does-it.pdf#page=60',
                       'https://odac.berkeley.edu/wayfinding/campus-buildings/gilman-hall']}
