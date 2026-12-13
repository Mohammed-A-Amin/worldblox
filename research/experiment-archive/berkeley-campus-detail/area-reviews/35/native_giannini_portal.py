"""Fit the measured Giannini southeast portal to a verified native campus shell."""

from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE = Path(__file__).resolve().parent
FEATURE = 'w24025042'
EDGE = FEATURE + '-e0006'
HOST = 'r01_c02_w24025042_0_0_0_building'
WALL = HOST + '-wall-finish'
COLLISION = 'Collision-' + HOST
PREFIX = 'r01_c02_giannini_southeast_portal_'
SCALE = .28
ASSET_SHA = 'ba81aaac22584ec83a0da38bd3ab5575038d4632fb067d4b101de5a9c6828776'
CONTROL_SHA = '585b8ba65939d45cd3cf276a597ef6063453e7934990af142f4f836338db0a7e'
HOST_SHA = {
    WALL: 'cd68e72a85f03a20e0a9d8f00e769d8643112a0a61af6468c12d192961bf733c',
    COLLISION: '460ef58faaaff3acd78942f0c00d18adc4a8a5b8b7f8b2983feb70c7c998767b',
    'Kit-Inset-Sash': '3e24ddf53dff9cd5cfe0adfb4d903205a730cfb68fd164cdf37c89eacc60a837',
}


def check_local_file(name, expected):
    path = HERE / name
    if checksum(path) != expected:
        raise ValueError(f'Giannini portal source changed: {name}')
    return path


def wall_frame(origin, edge):
    station, outward = map(np.asarray, (edge['axis'], edge['outward']))
    base = np.asarray(edge['start']) - origin[[0, 2]]

    def local(points):
        plan = points[..., [0, 2]] - base
        return np.stack((plan @ station, points[..., 1]+origin[1], plan @ outward), axis=-1)

    def assembled(points):
        plan = base + points[..., :1] * station + points[..., 2:] * outward
        return np.stack((plan[..., 0], points[..., 1]-origin[1], plan[..., 1]), axis=-1)

    return local, assembled


def find_package(path):
    tree = ET.parse(path)
    storage = children_by_name(tree.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(storage)['WorldbloxPreview'])
    return tree, payload, _value(payload['manifest'])


def mesh_from_triangle_points(points):
    return trimesh.Trimesh(points.reshape(-1, 3), np.arange(points.size//3).reshape(-1, 3), process=False)


def snapshot(metadata, arrays):
    entries = [row for row in metadata['meshes'] if row['node'] in HOST_SHA]
    if {entry['node'] for entry in entries} != HOST_SHA.keys() or len(entries) != len(HOST_SHA):
        raise ValueError('Giannini V6 host wall, collision proxy or sash kit is missing')
    meshes = {}
    for row in entries:
        blob = _native_blob(arrays[row['key']])
        if sha256(blob).hexdigest() != HOST_SHA[row['node']]:
            raise ValueError(f'Giannini V6 host geometry changed: {row["node"]}')
        meshes[row['node']] = (geometry_columns(row, blob)[0] + row['center']) * SCALE
    return meshes


def stock_sash_depth(payload, kit, local):
    parents = [payload['LocalFacadePlacements']]
    parents.extend(children_by_name(payload['FacadeBatches']).values() if 'FacadeBatches' in payload else ())
    rows = []
    for parent in parents:
        data = json.loads(_value(parent).text)
        entries = data['modules'] if isinstance(data, dict) else data
        rows.extend(row for row in entries if row['wall'] == 'w24025042-0-6' and row['kit'] == 'Inset-Sash')
    if not rows:
        raise ValueError('The expected native Giannini window modules are missing')
    depths = []
    for row in rows:
        qty = kit * [row.get('widthScale', 1), row.get('heightScale', 1), row.get('depthScale', 1)]
        dx, dz = row['along']
        x, y, z = qty.transpose(2, 0, 1)
        depths.append(local(np.stack((dx*x-dz*z,y,dz*x+dx*z), axis=-1) + row['xyz'])[..., 2].max())
    return float(max(depths))


def skins(source, records, local, assembled):
    output = {}
    for name in source.graph.nodes_geometry:
        transform, key = source.graph[name]
        mesh = source.geometry[key].copy().apply_transform(transform)
        output[name] = mesh
    front = output['stone-front']
    outlined = unary_union([Polygon(face[:, :2]) for face in local(front.triangles)])
    if outlined.geom_type != 'Polygon' or len(outlined.interiors) != 3:
        raise ValueError('Giannini portal has lost its three structural openings')
    frame = np.asarray(outlined.exterior.coords)[:-1]
    depth = np.c_[frame, np.ones(len(frame))] @ records['portal_plane_depth_coefficients_for_station_elevation_constant']
    raw = local(front.vertices)
    traced = np.c_[raw[:, :2], np.ones(len(raw))] @ records['portal_plane_depth_coefficients_for_station_elevation_constant']
    closure_residual = abs(raw[:, 2] - traced).max()
    if closure_residual > .003:
        raise ValueError(f'Giannini portal outer perimeter does not meet its closure: {closure_residual:.4f}m')
    # The measured surface is the front. These plain side returns close it against the mapped wall.
    ring = np.c_[frame, depth]
    back = ring.copy()
    back[:, 2] = -.01
    count = len(ring)
    ids = np.arange(count)
    after = (ids + 1) % count
    faces = np.vstack((np.c_[ids, after, after+count], np.c_[ids, after+count, ids+count]))
    join = trimesh.Trimesh(assembled(np.vstack((ring, back))), faces, process=False)
    join.visual = front.visual.copy()
    output['plain-perimeter-returns'] = join
    return output, float(closure_residual)


def grade_portal(model, records, local, assembled, native_wall):
    triplet = [np.asarray(outline).mean(axis=0) for outline in records['portal_openings_station_elevation_m_from_prior'].values()]
    face_points = np.array([*triplet, [10.0, 87.9], [14.7, 86.5]])
    eyes = assembled(np.c_[face_points, np.full(len(face_points), 3.0)])
    delta = assembled(np.c_[face_points, np.full(len(face_points), 2.0)]) - eyes
    groups = trimesh.util.concatenate(list(model.values()))
    most = trimesh.util.concatenate([groups, mesh_from_triangle_points(native_wall)])
    hits, indices, _ = most.ray.intersects_location(eyes, delta, multiple_hits=False)
    if len(indices)!=len(eyes):
        raise ValueError('Giannini packed portal lost an opening or facade ray')
    depths = local(hits[np.argsort(indices)])[:, 2]
    targets = [[.17, .36], [1.6, 1.79], [1.5, 1.72], [2.17, 2.45], [2.17, 2.45]]
    if any(not lo < actual < hi for actual, (lo, hi) in zip(depths, targets, strict=True)):
        raise ValueError(f'Giannini visual rays do not return the three measured openings: {depths}')
    return depths.tolist()


def replay_giannini_portal(place, manifest):
    """Add scoped visual parts and preserve the native Giannini collider and stock recipe."""
    place = Path(place)
    evidence = json.loads(check_local_file('measurements.json', CONTROL_SHA).read_bytes())
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    if not np.array_equal(origin, evidence['assembled_origin_m']) or manifest['meters_per_stud'] != SCALE:
        raise ValueError('Giannini portal requires the verified Berkeley coordinate frame')
    local, assembled = wall_frame(origin, evidence['walls'][EDGE])
    source = trimesh.load_scene(check_local_file('giannini-southeast-portal-patch.glb', ASSET_SHA), process=False)
    model, seam = skins(source, evidence, local, assembled)

    source_sha = checksum(place)
    conversion = place.with_name('conversion.json')
    prior_conversion = conversion.read_bytes()
    tree, payload, value = find_package(place)
    metadata = json.loads(value.text)
    if (metadata['metersPerStud'] != SCALE
            or json.loads(prior_conversion) != {'place': place.name, **metadata}
            or any(row['node'].startswith(PREFIX) for row in metadata['meshes'])):
        raise ValueError('Giannini native place scale, sidecar, or existing patches differ')
    arrays = children_by_name(payload['Geometry'])
    native = snapshot(metadata, arrays)
    old_depth = stock_sash_depth(payload, native['Kit-Inset-Sash'], local)
    opening_depth = min(local(mesh.vertices)[...,2].min() for name, mesh in model.items() if name.endswith('-back'))
    if old_depth >= opening_depth - .001:
        raise ValueError(f'Giannini fallback stock would intersect the photo-backed door: {old_depth:.3f}m')

    _, _, staged_geometry, staged_images, staged = preview_document('Giannini southeast portal', SCALE)
    packed = {}
    for name, mesh in model.items():
        color = mesh.visual.material.baseColorFactor
        colors = np.broadcast_to(color, (len(mesh.vertices),len(color)))
        node = PREFIX + name
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=colors)
        pack_node(np.eye(4), mesh, {'vertex_colors':colors}, np.zeros(3), SCALE, staged_geometry, staged_images, staged, node, None)
    staged_arrays = children_by_name(staged_geometry)
    for row in staged['meshes']:
        key = f"{row['node']}_{row['chunk']}"
        if key in arrays or row['maps']:
            raise ValueError(f'Unexpected Giannini welded texture or duplicate native key: {key}')
        blob = _native_blob(staged_arrays[row['key']])
        row = {**row, 'key': key, 'walkable': False, 'doubleSided': True}
        _verify_mesh(row, blob, metadata)
        triangles = (geometry_columns(row,blob)[0]+row['center'])*SCALE
        original = model[row['node'].removeprefix(PREFIX)].triangles
        if not np.allclose(triangles, original, atol=3e-5, rtol=0):
            raise ValueError(f'Giannini portal changed scale or location in native packaging: {key}')
        packed[row['node']] = mesh_from_triangle_points(triangles)
        put_bytes(payload['Geometry'], key, blob)
        metadata['meshes'].append(row)
    grades = grade_portal(packed, evidence, local, assembled, native[WALL])
    metadata['triangles'] = sum(row['faces'] for row in metadata['meshes'])
    value.text = json.dumps(metadata, separators=(',', ':'), allow_nan=False)
    new_sha = _publish(place, tree, metadata, conversion, prior_conversion)
    return {
        'feature': FEATURE, 'scope':'Three southeast portal bays and center stringcourse',
        'mesh_triangles':{node:len(body.faces) for node,body in packed.items()},
        'ground_photo_sources':[row['source_page'] for row in json.loads((HERE/'review.json').read_text())['sources'] if row['building']=='Giannini Hall'],
        'input_place_sha256':source_sha, 'place_sha256':new_sha, 'archive_sha256':ASSET_SHA,
        'opening_and_stone_ray_depths_m':grades, 'photo_held_door_iou':evidence['post_retrofit_cross_check']['held_door_polygon_iou'],
        'plain_unmeasured_perimeter_returns':True, 'perimeter_front_seam_error_m':seam,
        'retained_sash_max_outward_depth_m':old_depth, 'minimum_backing_clearance_m':opening_depth-old_depth,
        'suppressed_stock_ids':[],
        'original_native_collision':COLLISION, 'new_collision':False,
    }
