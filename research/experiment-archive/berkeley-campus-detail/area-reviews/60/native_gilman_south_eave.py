"""Replay the original survey-measured south return ledge on native Gilman Hall."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_surveyed_eaves import grade, points, from_triangles
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARCHIVE = ROOT/'build/campus-transferred-wall-ledges/tiles/r02_c06.glb'
ARCHIVE_SHA = 'f066470ee3d8a8f07cd1ed42ac508f65aaf0d0effb83177d1378a61d5a1288eb'
GROUND_PHOTO_SHA = '45071cf9293a15ac8c7d8832fd711347858341103c69f681a73bd9c36cd0cba5'
OBLIQUE_PHOTO_SHA = '3795bb0d857148d24d06459dc7b16b8db965e11b479eed4241631583f239b4a6'
TILE = 'r02_c06'
FEATURE = 'w24025037'
EDGE = FEATURE+'-e0002'
NODE = f'{TILE}_{FEATURE}_e0002_transfer_ledge'
ORIGIN = np.array([783.0683062573597,57.,405.1282866519269])
OFFSET = np.array([77.09169374264036,0.,-118.40828665192686])
SCALE = .28


def replay_gilman_south_eave(place, manifest):
    place = Path(place)
    tile, = (row for row in manifest['tiles'] if row['id']==TILE)
    if (manifest['meters_per_stud']!=SCALE or not np.array_equal(manifest['assembled_origin_east_up_south_m'],ORIGIN)
            or not np.array_equal(tile['translation_in_assembled_m'],OFFSET) or checksum(ARCHIVE)!=ARCHIVE_SHA
            or checksum(HERE/'coro-2009.jpg')!=GROUND_PHOTO_SHA or checksum(HERE/'gilman-campanile.jpg')!=OBLIQUE_PHOTO_SHA):
        raise ValueError('Gilman south ledge requires the verified assembly frame and source archive')
    controls = ROOT/'build/wall-observability'
    edge = json.loads((controls/'edges.json').read_bytes())['features'][EDGE]
    ledger = json.loads((ROOT/'research/transfer/walking-facades/attached-ledges.json').read_bytes())
    fit, = next(r['features'] for r in ledger if r['edge']==EDGE)
    archive = trimesh.load_scene(ARCHIVE,process=False)
    pose, key = archive.graph[NODE]
    mesh = archive.geometry[key].copy().apply_transform(pose).apply_translation(OFFSET)
    if len(mesh.faces)!=12:
        raise ValueError('Gilman south ledge archived solid differs')
    source_sha = checksum(place)
    conversion = place.with_name('conversion.json'); prior = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value = _value(payload['manifest']); metadata = json.loads(value.text)
    if metadata['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**metadata} or any(r['node']==NODE for r in metadata['meshes']):
        raise ValueError('Gilman south ledge requires a fresh compatible native package')
    arrays = children_by_name(payload['Geometry'])
    native = {row['node']: ORIGIN+(geometry_columns(row,_native_blob(arrays[row['key']]))[0]+row['center'])*SCALE
              for row in metadata['meshes'] if f'_{FEATURE}_' in row['node'] and not row.get('collisionProxy')}
    if not any(name.endswith('-wall-finish') for name in native):
        raise ValueError('The native Gilman south wall is missing')
    _, _, staged_geometry, staged_images, staged = preview_document('Gilman south ledge',SCALE)
    pack_node(np.eye(4),mesh,{'vertex_colors':mesh.visual.vertex_colors},np.zeros(3),SCALE,
              staged_geometry,staged_images,staged,NODE,None)
    row, = staged['meshes']
    blob = _native_blob(children_by_name(staged_geometry)[row['key']])
    row = {**row,'key':NODE+'_1','walkable':False}
    if row['key'] in arrays or row['maps']:
        raise ValueError('Gilman south ledge native key or textures differ')
    _verify_mesh(row,blob,metadata)
    corners = (geometry_columns(row,blob)[0]+row['center'])*SCALE
    if not np.allclose(corners,mesh.triangles,rtol=0,atol=3e-5):
        raise ValueError('Gilman south ledge moved during native packaging')
    ledge = from_triangles(ORIGIN+corners)
    host = from_triangles(np.concatenate(list(native.values())))
    with np.load(controls/'evaluation_only_lidar.npz') as flight:
        quality = grade(host,ledge,edge,fit,flight[EDGE])
    if quality['reference_count']!=48 or quality['maximum_join_gap_m']>.012 or quality['mae_after_m']>=quality['mae_before_m']*.35:
        raise ValueError('Gilman south ledge fails the current regional geometry grade')
    s = np.linspace(fit['start_m']+.10,fit['end_m']-.10,24)
    probes = points(edge,s,np.full(len(s),.5*fit['outward_m']),np.full(len(s),fit['height_m']+3.))
    check = trimesh.util.concatenate([host,ledge]); down = np.tile([0.,-1.,0.],(len(s),1))
    hits, ids, _ = check.ray.intersects_location(probes,down,multiple_hits=False)
    if len(ids)!=len(s) or not np.allclose(hits[:,1],fit['height_m'],rtol=0,atol=.002):
        raise ValueError('Current native geometry obscures the measured Gilman south ledge')
    put_bytes(payload['Geometry'],row['key'],blob)
    metadata['meshes'].append(row); metadata['triangles']+=row['faces']
    value.text = json.dumps(metadata,separators=(',',':'),allow_nan=False)
    digest = _publish(place,tree,metadata,conversion,prior)
    return {'feature':FEATURE,'edge':EDGE,'input_place_sha256':source_sha,'place_sha256':digest,
            'mesh_triangles':{NODE:12},'source_sha256':ARCHIVE_SHA,'grade':quality,'visible_ledge_rays':len(ids),
            'new_collision':False,'outward_depth_m':fit['outward_m'],'length_m':fit['end_m']-fit['start_m'],
            'surface_notes':'Ground photograph identifies the building material; the oblique shows the gable. Airborne returns determine geometry.',
            'estimated_profile':'0.10m thickness, underside and procedural color are archive approximations.',
            'older_flight_selection_conditioned':True,
            'sources':['https://commons.wikimedia.org/wiki/File:Gilman_Hall,_UC_Berkeley_-_Front_Entrance.jpg',
                       'https://commons.wikimedia.org/wiki/File:Gilman_Hall_from_Sather_Tower_(52080995298).jpg',
                       'https://chemistry.berkeley.edu/happy-100th-birthday-gilman-hall']}
