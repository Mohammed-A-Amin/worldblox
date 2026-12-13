"""Replay one measured Grace Garden eave solid on the existing Berkeley host."""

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
TILE = 'r00_c01'
FEATURE = 'w826209393'
EDGE = FEATURE + '-e0008'
HOST = f'{TILE}_{FEATURE}_0_0_0_building'
NODE = f'{TILE}_{FEATURE}_e0008_transfer_ledge_surveyed_eaves'
WALL = HOST + '-wall-finish'
ROOF = HOST + '-roof-finish'
ASSET_SHA = '1640736ff9663bf52d8ff4c6b67a4d236587278b5d3bf1309c1fc63ef9ecea79'
SOURCE = ROOT / 'build/campus-surveyed-eaves/tiles/r00_c01.glb'
SCALE = .28
ORIGIN = np.array([783.0683062573597, 57.0, 405.1282866519269])
TILE_DELTA = np.array([-639.7083062573597, 0.0, -405.1282866519269])
START = np.array([214.73668632048052, 60.647149541254535])
AXIS = np.array([.09120729747498464, .9958319280316884])
OUTWARD = np.array([.9958319280316884, -.09120729747498464])
STATION = (1.625, 33.125)
TOP, WIDTH = 83.19000244140625, 1.5705158710479736


def points(station, depth, height):
    xy = START + station[..., None]*AXIS + depth[..., None]*OUTWARD
    return np.column_stack((xy[:, 0], height, xy[:, 1]))


def from_triangles(tri):
    return trimesh.Trimesh(tri.reshape(-1,3), np.arange(tri.size//3).reshape(-1,3), process=False)


def grade(wall, body):
    station = np.linspace(*STATION, 42)
    seam = points(station, np.full(42,-.025), np.full(42,TOP))
    max_gap = float(trimesh.proximity.closest_point(wall,seam)[1].max())
    if max_gap > .030:
        raise ValueError(f'Grace Garden eave does not meet the current native wall ({max_gap:.3f}m)')
    with np.load(ROOT/'build/wall-observability/evaluation_only_lidar.npz') as flight:
        station,depth,height,cls,first,last = flight[EDGE].T
    take = ((station>=STATION[0]) & (station<=STATION[1]) & (depth>=-.1) & (depth<WIDTH+.30)
            & (abs(height-TOP)<.30) & ((cls==6) | ((cls==1) & (first==1) & (last==1))))
    samples = points(station[take],depth[take],height[take])
    meshes = [wall,trimesh.util.concatenate([wall,body])]
    before, after = (float(trimesh.proximity.closest_point(mesh,samples)[1].mean()) for mesh in meshes)
    if len(samples) != 149 or after >= min(.05, before*.25):
        raise ValueError('Grace Garden archived eave fails the current native LiDAR comparison')
    return {'reference_count':len(samples), 'mae_before_m':before, 'mae_after_m':after,
            'maximum_join_probe_distance_m':max_gap, 'join_probes':len(seam)}


def replay_grace_garden_eave(place, manifest):
    place = Path(place)
    tile, = (w for w in manifest['tiles'] if w['id']==TILE)
    if (manifest['meters_per_stud']!=SCALE or not np.allclose(manifest['assembled_origin_east_up_south_m'],ORIGIN,atol=1e-7,rtol=0)
            or not np.allclose(tile['translation_in_assembled_m'],TILE_DELTA,atol=1e-7,rtol=0)
            or checksum(SOURCE)!=ASSET_SHA):
        raise ValueError('Grace Garden roof archive or assembly frame changed')
    archived = trimesh.load_scene(SOURCE,process=False)
    pose,key = archived.graph[NODE]
    mesh = archived.geometry[key].copy().apply_transform(pose).apply_translation(TILE_DELTA)
    if len(mesh.faces)!=12:
        raise ValueError('Grace Garden replay needs the exact archived 12-face solid')

    source_sha = checksum(place)
    conversion = place.with_name('conversion.json')
    prior = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value = _value(payload['manifest'])
    metadata = json.loads(value.text)
    if metadata['metersPerStud']!=SCALE or json.loads(prior)!={'place':place.name,**metadata}:
        raise ValueError('Grace Garden native scale or conversion sidecar differs')
    arrays = children_by_name(payload['Geometry'])
    native = {row['node']: row for row in metadata['meshes'] if row['node'] in {WALL,ROOF}}
    if native.keys()!={WALL,ROOF} or any(row['node']==NODE for row in metadata['meshes']):
        raise ValueError('Grace Garden native host is incomplete or already has the eave')
    native_parts = [ORIGIN+(geometry_columns(row,_native_blob(arrays[row['key']]))[0]+row['center'])*SCALE
                    for row in native.values()]

    _, _, staged_geometry, staged_images, staged = preview_document('Grace Garden eave',SCALE)
    pack_node(np.eye(4),mesh,{'vertex_colors':mesh.visual.vertex_colors},np.zeros(3),SCALE,
              staged_geometry,staged_images,staged,NODE,None)
    row, = staged['meshes']
    blob = _native_blob(children_by_name(staged_geometry)[row['key']])
    row = {**row,'key':NODE+'_1','walkable':False}
    if row['key'] in arrays or row['maps']:
        raise ValueError('Grace Garden replay would add a conflicting key or texture')
    _verify_mesh(row,blob,metadata)
    vertices = (geometry_columns(row,blob)[0]+row['center'])*SCALE
    if not np.allclose(vertices,mesh.triangles,atol=3e-5,rtol=0):
        raise ValueError('Grace Garden eave changed geometry when packed')
    report = grade(from_triangles(np.concatenate(native_parts)),from_triangles(ORIGIN+vertices))
    put_bytes(payload['Geometry'],row['key'],blob)
    metadata['meshes'].append(row)
    metadata['triangles'] += row['faces']
    value.text = json.dumps(metadata,separators=(',',':'),allow_nan=False)
    digest = _publish(place,tree,metadata,conversion,prior)
    return {'feature':FEATURE,'edge':EDGE,'input_place_sha256':source_sha,'place_sha256':digest,
            'mesh_triangles':{NODE:12},'source_sha256':ASSET_SHA,'new_collision':False,
            'grade':report,'survey_scope':'Older flight participated in archive selection.',
            'estimated_profile':'Underside, color and 0.10m fascia thickness are inherited estimates.'}
