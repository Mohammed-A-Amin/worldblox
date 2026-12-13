"""Replay compatible, survey-matched P477 eave solids onto the current native campus."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

ROOT = Path(__file__).resolve().parents[4]
ARCHIVE = ROOT/'build/campus-surveyed-eaves'
CONTROLS = ROOT/'build/wall-observability'
FIT = ROOT/'research/transfer/walking-facades/eave-transfer.json'
SOURCES = {
    ARCHIVE/'manifest.json':'5cd3044fec381e32ec579edff4127430cb1b2191413a012073e157037c142a57',
    CONTROLS/'edges.json':'2a5fa47d0a3da6b0789f4d15fa1464695f11c7e9a67199db8d236c5d2dbb770b',
    FIT:'fc8c408b301b0a00cf9314908020d0e5397cfb6e7b9aa358629da0a09a153e7e',
}
COUNTS = {'w109189911':92,'w109190447':88,'w185769363':76,'w24025437':76,'w473599694':35,'w826209393':149}
SCALE = .28


def points(edge, station, depth, height):
    xy = np.asarray(edge['start']) + station[...,None]*edge['axis'] + depth[...,None]*edge['outward']
    return np.column_stack((xy[:,0],height,xy[:,1]))


def from_triangles(tri):
    return trimesh.Trimesh(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3),process=False)


def grade(host, assembled_eave, edge, fit, flight):
    start,end,top,width = (fit[k] for k in ('start_m','end_m','height_m','outward_m'))
    station = np.linspace(start+.05,end-.05,42)
    profiles = np.linspace(top-.10,top,11)
    seams = points(edge,np.repeat(station,len(profiles)),np.zeros(len(station)*len(profiles)),np.tile(profiles,len(station)))
    distances = trimesh.proximity.closest_point(host,seams)[1].reshape(len(station),len(profiles))
    join = float(distances.min(axis=1).max())
    x,d,y,classification,first,last = flight.T
    keep = ((x>=start) & (x<=end) & (d>=-.1) & (d<width+.30) & (abs(y-top)<.30)
            & ((classification==6) | ((classification==1) & (first==1) & (last==1))))
    samples = points(edge,x[keep],d[keep],y[keep])
    combined = trimesh.util.concatenate([host,assembled_eave])
    before,after = [float(trimesh.proximity.closest_point(mesh,samples)[1].mean()) for mesh in (host,combined)]
    return {'reference_count':len(samples),'mae_before_m':before,'mae_after_m':after,
            'maximum_join_gap_m':join,'join_probes':len(station)}


def obrien_overlap_guard(payload, metadata, arrays, wall, archived, origin, edge):
    axis, outward, start = (np.asarray(edge[k]) for k in ('axis','outward','start'))

    def local(triangles):
        plan = triangles[..., [0,2]]-start
        return np.stack((plan@axis,triangles[...,1],plan@outward),axis=-1)

    box = local(archived.triangles)
    low, high = box.min(axis=(0,1)), box.max(axis=(0,1))
    span = np.linspace(low[0]+.05,high[0]-.05,42)
    heights = np.linspace(low[1]+.01,high[1]-.01,3)
    eyes = points(edge,np.repeat(span,3),np.full(len(span)*3,2.5),np.tile(heights,len(span)))
    rays = np.broadcast_to([-outward[0],0,-outward[1]],eyes.shape)
    hits, ids, _ = wall.ray.intersects_location(eyes,rays,multiple_hits=False)
    depth = (hits[:,[0,2]]-start)@outward
    if len(ids)!=len(eyes) or (depth<low[2]+.02).any() or (depth>.15).any():
        raise ValueError('O’Brien eave does not physically intersect its present wall')

    templates, support = {}, []
    batches = [payload['LocalFacadePlacements']]
    if 'FacadeBatches' in payload:
        batches.extend(children_by_name(payload['FacadeBatches']).values())
    placements = []
    for item in batches:
        contents = json.loads(_value(item).text)
        placements.extend(row for row in (contents['modules'] if isinstance(contents,dict) else contents)
                          if row['feature']=='w109190447')
    names = {'Kit-'+row['kit'] for row in placements}
    for row in metadata['meshes']:
        name = row['node']
        participant = name in names
        walkable = row.get('walkable') and name.startswith(('r01_c04_','r01_c05_')) and 'building' not in name
        if not (participant or walkable):
            continue
        tri = (geometry_columns(row,_native_blob(arrays[row['key']]))[0]+row['center'])*SCALE
        if participant:
            templates.setdefault(name,[]).append(tri)
        if walkable:
            q = local(tri+origin)
            near = ((q.max(axis=1)[:,[0,2]]>=low[[0,2]])&(q.min(axis=1)[:,[0,2]]<=high[[0,2]])).all(axis=1)
            if near.any():
                support.append(q[near,:,1].max())
    if not support or low[1]-max(support)<3:
        raise ValueError('O’Brien eave does not have safe measured clearance over the native path')
    for item in placements:
        template = np.concatenate(templates['Kit-'+item['kit']])
        scaled = template * [item.get(k,1) for k in ('widthScale','heightScale','depthScale')]
        dx,dz = item['along']
        x,y,z = scaled.transpose(2,0,1)
        placed = local(np.stack((dx*x-dz*z,y,dz*x+dx*z),axis=-1)+item['xyz']+origin)
        if (placed.max(axis=(0,1))>=low).all() and (placed.min(axis=(0,1))<=high).all():
            raise ValueError(f"O’Brien eave overlaps the current facade module {item['id']}")
    return {'wall_intersection_probes':len(eyes), 'wall_depth_range_m':[float(depth.min()),float(depth.max())],
            'slab_embedment_m':[float(depth.min()-low[2]),float(depth.max()-low[2])],
            'minimum_walkable_clearance_m':float(low[1]-max(support)),
            'retained_facade_modules_checked':len(placements),'highest_fascia_m':float(high[1])}


def replay_surveyed_eaves(place, manifest, *, features=None):
    """Install only archived eaves that seat against the current place and improve measured coverage."""
    place = Path(place)
    for path, expected in SOURCES.items():
        if checksum(path)!=expected:
            raise ValueError(f'P477 archives or survey controls changed: {path}')
    archive_manifest = json.loads((ARCHIVE/'manifest.json').read_bytes())
    if any(not np.array_equal(manifest[k],archive_manifest[k]) for k in ('assembled_origin_east_up_south_m','bounds_wsen','meters_per_stud')):
        raise ValueError('P477 eaves require their original Berkeley coordinate frame')
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    archive_tiles = {row['id']:row for row in archive_manifest['tiles']}
    owners = {row['id']:row['owner'] for row in archive_manifest['features'] if row['id'] in COUNTS}
    actual_tiles = {row['id']:row for row in manifest['tiles']}
    edges = json.loads((CONTROLS/'edges.json').read_bytes())['features']
    fits = json.loads(FIT.read_bytes())['rows']
    if features is not None:
        if not set(features)<=COUNTS.keys():
            raise ValueError('Unknown P477 eave feature')
        fits = [fit for fit in fits if fit['host'] in features]

    source_sha = checksum(place)
    conversion = place.with_name('conversion.json')
    prior = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value = _value(payload['manifest'])
    metadata = json.loads(value.text)
    if metadata['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**metadata}:
        raise ValueError('P477 native scale or conversion sidecar differs')
    arrays = children_by_name(payload['Geometry'])
    retained = []
    accepted, held, counts = {},{},{}
    with np.load(CONTROLS/'evaluation_only_lidar.npz') as older:
        for candidate in fits:
            feature, edge_id = candidate['host'],candidate['edge']
            fit, = candidate['features']
            edge, tile = edges[edge_id],owners[feature]
            source_tile, current_tile = archive_tiles[tile],actual_tiles[tile]
            asset = ARCHIVE/'tiles'/f'{tile}.glb'
            offset = source_tile['translation_in_assembled_m']
            if checksum(asset)!=source_tile['sha256'] or not np.allclose(offset,current_tile['translation_in_assembled_m'],rtol=0,atol=1e-7):
                raise ValueError(f'P477 archived tile or origin differs: {tile}')
            host_token = f'_{feature}_'
            node = f"{tile}_{feature}_{edge_id.split('-')[-1]}_transfer_ledge_surveyed_eaves"
            if any(row['node']==node for row in metadata['meshes']):
                held[feature] = {'why':'matching archived node already present'}
                continue
            native = [row for row in metadata['meshes'] if host_token in row['node'] and not row.get('collisionProxy')]
            if not any(row['node'].endswith('-wall-finish') for row in native):
                held[feature] = {'why':'current host wall is missing'}
                continue
            archive = trimesh.load_scene(asset,process=False)
            pose,key = archive.graph[node]
            mesh = archive.geometry[key].copy().apply_transform(pose).apply_translation(offset)
            if len(mesh.faces)!=12:
                raise ValueError(f'P477 replay needs the unchanged 12-face solid at {feature}')
            unpacked = [origin+(geometry_columns(row,_native_blob(arrays[row['key']]))[0]+row['center'])*SCALE
                        for row in native]
            current = from_triangles(np.concatenate(unpacked))
            positioned = mesh.copy().apply_translation(origin)
            result = grade(current,positioned,edge,fit,older[edge_id])
            if result['reference_count']!=COUNTS[feature]:
                raise ValueError(f'P477 older flight sample count changed at {feature}')
            matched_join = result['maximum_join_gap_m'] <= .035
            if feature=='w109190447':
                host_wall = from_triangles(np.concatenate([part for row,part in zip(native,unpacked,strict=True)
                                                          if row['node'].endswith('-wall-finish')]))
                contact = obrien_overlap_guard(payload,metadata,arrays,host_wall,positioned,origin,edge)
                result.update(contact, unmoved_archive_material_and_shape=True)
                result['mapped_plane_clearance_m'] = result.pop('maximum_join_gap_m')
                matched_join = True
            if not matched_join or result['mae_after_m']>=min(.055,result['mae_before_m']*.35):
                held[feature] = {'why':'current geometry lacks attachment or a measurable improvement',**result}
                continue
            _, _, staged_geometry, staged_images, staged = preview_document('P477 surveyed eave',SCALE)
            pack_node(np.eye(4),mesh,{'vertex_colors':mesh.visual.vertex_colors},np.zeros(3),SCALE,
                      staged_geometry,staged_images,staged,node,None)
            row, = staged['meshes']
            blob = _native_blob(children_by_name(staged_geometry)[row['key']])
            row = {**row,'key':node+'_1','walkable':False}
            if row['key'] in arrays or row['maps']:
                raise ValueError(f'P477 replay adds a conflicting key or texture at {feature}')
            _verify_mesh(row,blob,metadata)
            vertices = (geometry_columns(row,blob)[0]+row['center'])*SCALE
            if not np.allclose(vertices,mesh.triangles,rtol=0,atol=3e-5):
                raise ValueError(f'P477 eave changed geometry when packed at {feature}')
            retained.append((row,blob))
            counts[node] = row['faces']
            accepted[feature] = {'edge':edge_id,'source_sha256':source_tile['sha256'],**result}
    if not retained:
        return {'input_place_sha256':source_sha,'place_sha256':source_sha,'held':held,'mesh_triangles':{}}
    for row,blob in retained:
        put_bytes(payload['Geometry'],row['key'],blob)
        metadata['meshes'].append(row)
    metadata['triangles'] += sum(counts.values())
    value.text = json.dumps(metadata,separators=(',',':'),allow_nan=False)
    digest = _publish(place,tree,metadata,conversion,prior)
    return {'input_place_sha256':source_sha,'place_sha256':digest,'mesh_triangles':counts,
            'accepted':accepted,'held':held,'new_collision':False,
            'survey_scope':'Older flight participated in archive selection.',
            'estimated_profile':'Undersides, color and 0.10m fascia thickness are inherited estimates.'}


def replay_obrien_eave(place, manifest):
    return replay_surveyed_eaves(place,manifest,features={'w109190447'})
