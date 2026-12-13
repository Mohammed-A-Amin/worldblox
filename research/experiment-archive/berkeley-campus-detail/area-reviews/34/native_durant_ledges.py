"""Replay the verified exterior wall projections on Durant Hall without changing its apertures."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_surveyed_eaves import from_triangles, grade, points
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TILE = 'r03_c04'
FEATURE = 'w24025026'
ARCHIVE = ROOT/'build/campus-transferred-wall-ledges/tiles'/f'{TILE}.glb'
CONTROLS = ROOT/'build/wall-observability'
FIT = ROOT/'research/transfer/walking-facades/attached-ledges.json'
SOURCES = {
    ARCHIVE: '453ad55523ae7ae85a29335cb63265bfb7e64a5f3d2e579a998c93135636718a',
    FIT: '1eb5b4b5cb61326c87dffc0bd06fe3b6711a15ef8828234c3fa8cdfaa14c6eb7',
    CONTROLS/'edges.json': '2a5fa47d0a3da6b0789f4d15fa1464695f11c7e9a67199db8d236c5d2dbb770b',
    CONTROLS/'evaluation_only_lidar.npz': '461d78d9b7624d90abcfc11c4e6193742676f2836c1ffd8273a1358a75d30ee7',
    HERE/'durant-commons.jpg': 'cdcadd4951318ccc057e32c510e916f3f098a1917af538d55d80d4cdc43dbdbb',
    HERE/'durant-west-odac.jpg': '1140a7b564c5023989b1af7e2561ad919ccbc42029e9f3443fd029702b96af8f',
}
EDGES = {FEATURE+'-e0001': ('west',37), FEATURE+'-e0004': ('south',31)}
ORIGIN = np.array([783.0683062573597,57.,405.1282866519269])
OFFSET = np.array([-209.62830625735967,0.,24.951713348073156])
SCALE = .28


def _visible(mesh, edge, fit):
    stations = np.linspace(fit['start_m']+.10,fit['end_m']-.10,24)
    width, height = fit['outward_m'], fit['height_m']
    outward = np.asarray(edge['outward'])
    above = points(edge,stations,np.full(24,.55*width),np.full(24,height+3))
    ground = points(edge,stations,np.full(24,3.5),np.full(24,height-.05))
    h_top, _, _ = mesh.ray.intersects_location(above,np.broadcast_to([0,-1,0],above.shape),multiple_hits=False)
    h_side, _, _ = mesh.ray.intersects_location(
        ground,np.broadcast_to([-outward[0],0,-outward[1]],ground.shape),multiple_hits=False,
    )
    exterior_depth = (h_side[:,[0,2]]-edge['start'])@outward
    return [int(np.count_nonzero(abs(h_top[:,1]-height)<.002)),
            int(np.count_nonzero(abs(exterior_depth-width)<.002))]


def _facade_boxes(payload, metadata, arrays):
    placements = [payload['LocalFacadePlacements']]
    if 'FacadeBatches' in payload:
        placements.extend(children_by_name(payload['FacadeBatches']).values())
    modules = []
    for value in placements:
        data = json.loads(_value(value).text)
        modules.extend(row for row in (data['modules'] if isinstance(data,dict) else data) if row['feature']==FEATURE)
    keys = {'Kit-'+row['kit'] for row in modules}
    native = {}
    for row in metadata['meshes']:
        if row['node'] in keys:
            corners = (geometry_columns(row,_native_blob(arrays[row['key']]))[0]+row['center'])*SCALE
            native.setdefault(row['node'],[]).append(corners)
    bounds = []
    for row in modules:
        corners = np.concatenate(native['Kit-'+row['kit']])
        corners *= [row.get(k,1) for k in ('widthScale','heightScale','depthScale')]
        dx,dz = row['along']
        x,y,z = corners.transpose(2,0,1)
        oriented = np.stack((dx*x-dz*z,y,dz*x+dx*z),axis=-1)+row['xyz']+ORIGIN
        bounds.append((row['id'], oriented))
    return bounds


def replay_durant_ledges(place, manifest):
    """Add both measured projections after verifying current wall fit and facade clearance."""
    place = Path(place)
    tile, = (row for row in manifest['tiles'] if row['id']==TILE)
    if (manifest['meters_per_stud']!=SCALE or not np.array_equal(manifest['assembled_origin_east_up_south_m'],ORIGIN)
            or not np.array_equal(tile['translation_in_assembled_m'],OFFSET)):
        raise ValueError('Durant wall projections require the original assembly frame')
    for path, digest in SOURCES.items():
        if checksum(path)!=digest:
            raise ValueError(f'Durant wall projection evidence changed: {path}')

    edges = json.loads((CONTROLS/'edges.json').read_bytes())['features']
    measurements = {row['edge']: row['features'][0] for row in json.loads(FIT.read_bytes()) if row['edge'] in EDGES}
    archive = trimesh.load_scene(ARCHIVE,process=False)
    source_sha = checksum(place)
    conversion = place.with_name('conversion.json')
    prior = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value = _value(payload['manifest'])
    metadata = json.loads(value.text)
    if metadata['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**metadata}:
        raise ValueError('Durant native package and conversion differ')
    arrays = children_by_name(payload['Geometry'])
    host_rows = [row for row in metadata['meshes'] if f'_{FEATURE}_' in row['node'] and not row.get('collisionProxy')]
    if not any(row['node'].endswith('-wall-finish') for row in host_rows):
        raise ValueError('Durant native wall is missing')
    host = from_triangles(np.concatenate([
        ORIGIN+(geometry_columns(row,_native_blob(arrays[row['key']]))[0]+row['center'])*SCALE for row in host_rows
    ]))
    facade = _facade_boxes(payload,metadata,arrays)

    staged = {}
    with np.load(CONTROLS/'evaluation_only_lidar.npz') as flight:
        for edge_id, (side, count) in EDGES.items():
            edge, fit = edges[edge_id], measurements[edge_id]
            node = f'{TILE}_{edge_id.replace("-","_")}_transfer_ledge'
            if any(row['node']==node for row in metadata['meshes']):
                raise ValueError(f'Durant wall projection already present: {node}')
            pose, key = archive.graph[node]
            surface = archive.geometry[key].copy().apply_transform(pose).apply_translation(OFFSET)
            if len(surface.faces)!=12:
                raise ValueError(f'Durant wall projection archive differs: {node}')
            _, _, geometry, images, packing = preview_document(node,SCALE)
            pack_node(np.eye(4),surface,{'vertex_colors':surface.visual.vertex_colors},np.zeros(3),SCALE,
                      geometry,images,packing,node,None)
            row, = packing['meshes']
            blob = _native_blob(children_by_name(geometry)[row['key']])
            row = {**row,'key':node+'_1','walkable':False}
            if row['key'] in arrays or row['maps']:
                raise ValueError(f'Durant wall projection native key or textures differ: {node}')
            _verify_mesh(row,blob,metadata)
            corners = (geometry_columns(row,blob)[0]+row['center'])*SCALE
            if not np.allclose(corners,surface.triangles,rtol=0,atol=3e-5):
                raise ValueError(f'Durant wall projection moved during packing: {node}')
            ledge = from_triangles(ORIGIN+corners)
            quality = grade(host,ledge,edge,fit,flight[edge_id])
            visible = _visible(trimesh.util.concatenate([host,ledge]),edge,fit)
            if (quality['reference_count']!=count or quality['maximum_join_gap_m']>.005
                    or quality['mae_after_m']>=quality['mae_before_m']*.25 or visible!=[24,24]):
                raise ValueError(f'Durant wall projection fails current geometry check: {node}, {quality}, {visible}')
            for module_id, module in facade:
                low, high = module.min(axis=(0,1)),module.max(axis=(0,1))
                if (high>=ledge.bounds[0]).all() and (low<=ledge.bounds[1]).all():
                    raise ValueError(f'Durant wall projection intersects facade module bounds: {node}, {module_id}')
            staged[side] = (row, blob, quality, visible, fit)
    for row, blob, _, _, _ in staged.values():
        put_bytes(payload['Geometry'],row['key'],blob)
        metadata['meshes'].append(row)
        metadata['triangles']+=row['faces']
    value.text = json.dumps(metadata,separators=(',',':'),allow_nan=False)
    digest = _publish(place,tree,metadata,conversion,prior)
    return {
        'feature': FEATURE, 'input_place_sha256': source_sha, 'place_sha256': digest,
        'mesh_triangles': {row['node']:row['faces'] for row,_,_,_,_ in staged.values()},
        'walls': {
            side: {'edge':fit['edge'],'grade':quality,'visible_rays_above':visible[0],'visible_rays_exterior':visible[1],
                   'span_m':fit['end_m']-fit['start_m'],'outward_depth_m':fit['outward_m']}
            for side, (_,_,quality,visible,fit) in staged.items()
        },
        'retained_facade_modules_checked': len(facade), 'new_collision': False,
        'geometry_basis': 'Photographs identify west frontage and south return. Two airborne surveys locate the projections.',
        'estimated_profile': 'The archived 0.10 m profile, underside and procedural color are approximations.',
        'older_flight_selection_conditioned': True,
        'reference_hashes': {str(path.relative_to(ROOT)):digest for path,digest in SOURCES.items()},
        'source_pages': ['https://commons.wikimedia.org/wiki/File:Durant_Hall_-_2015-07-25.JPG',
                         'https://odac.berkeley.edu/wayfinding/campus-buildings/durant-hall'],
    }
