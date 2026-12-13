"""Replay the closed, photo-fitted McLaughlin Hall west doorway."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from worldblox.experiment import mesh_heights
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

FEATURE = 'w24025435'
EDGE = FEATURE + '-e0005'
TILE = 'r01_c04'
WALL = f'{TILE}_{FEATURE}_0_0_0_building-wall-finish'
NODE = f'{TILE}_{FEATURE}_west_original_entry'
ORIGIN = np.array([783.0683062573597, 57., 405.1282866519269])
START = np.array([679.7560809536403, 190.55458699252796])
AXIS = np.array([-.2876884543204382, -.9577240485916165])
OUT = np.array([-.9577240485916165, .2876884543204382])
SCALE = .28
SPAN = (8.85, 11.35)
SILL = 94.40
HEAD = 96.38
BASES = {
    'trim-w24025435-0-0-base-0-2': (8.606123567758454, 'left'),
    'trim-w24025435-0-0-base-0-3': (11.97657299447834, 'right'),
}

def world(station, depth, height):
    xz = START + np.asarray(station)[..., None] * AXIS + np.asarray(depth)[..., None] * OUT
    return np.stack((xz[..., 0], np.broadcast_to(height, xz.shape[:-1]), xz[..., 1]), axis=-1)


def as_mesh(triangles):
    vertices, index = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    return trimesh.Trimesh(vertices=vertices, faces=index.reshape(-1, 3), process=False)


def decode(row, arrays):
    return (geometry_columns(row, _native_blob(arrays[row['key']]))[0] + row['center']) * SCALE + ORIGIN


def ground_at_entry(metadata, arrays):
    xz = world(np.linspace(*SPAN, 9), .04, 0)[:, [0, 2]]
    parts = []
    for row in metadata['meshes']:
        name = row['node']
        if not name.startswith(TILE + '_') or not row.get('walkable'):
            continue
        if not (name.endswith('_ground') or '_pavers_' in name or '_concrete_' in name):
            continue
        tri = decode(row, arrays)
        horizontal = tri[:, :, [0, 2]]
        keep = ((horizontal.min(1) <= xz.max(0)) & (horizontal.max(1) >= xz.min(0))).all(axis=1)
        if keep.any():
            parts.append(tri[keep])
    if not parts:
        raise ValueError("No packed terrain triangles intersect the west entry")
    levels = mesh_heights(as_mesh(np.concatenate(parts)), xz)
    if not np.isfinite(levels).all() or np.max(levels) >= SILL or np.min(levels) < 93.0:
        raise ValueError(f'Unexpected native ground at McLaughlin doorway: {levels}')
    return levels


def trim_edits(payload):
    config = _value(payload['LocalFacadePlacements'])
    root = json.loads(config.text)
    sources = [(config, root['modules'], root)]
    if 'FacadeBatches' in payload:
        for item in children_by_name(payload['FacadeBatches']).values():
            value = _value(item)
            sources.append((value, json.loads(value.text), None))
    seen = {}
    edits = []
    for value, rows, container in sources:
        changed = False
        for row in rows:
            if row['id'] not in BASES:
                continue
            old_station, side = BASES[row['id']]
            at = np.asarray(row['xyz']) + ORIGIN
            station = (at[[0, 2]] - START) @ AXIS
            if (row['id'] in seen or row['kit'] != 'BaseCourse'
                or row['wall'] != FEATURE + '-0-0' or row['tile'] != TILE
                or not np.allclose(row['along'], AXIS) or abs(old_station - station) > .02
                or abs(row['widthScale'] - 2.9914727) > 1e-5):
                raise ValueError(f'McLaughlin base module changed: {row["id"]}')
            # The recessed BaseCourse template is four studs wide.
            half = row['widthScale'] * 4 * SCALE / 2
            low, high = (station - half, SPAN[0]) if side == 'left' else (SPAN[1], station + half)
            new_width = (high - low) / (4 * SCALE)
            shift = ((low + high) / 2 - station) * AXIS
            seen[row['id']] = {'old_width_m': 2 * half, 'new_width_m': high - low}
            row['widthScale'] = new_width
            row['xyz'][0] += shift[0]
            row['xyz'][2] += shift[1]
            changed = True
        if changed:
            edits.append((value, rows if container is None else container))
    if seen.keys() != BASES.keys():
        raise ValueError('The expected McLaughlin base modules were not both found')
    return edits, seen


def doorway(bottom):
    stone = (170, 164, 149, 255)
    trim = (184, 178, 161, 255)
    bronze = (58, 50, 40, 255)
    glass = (52, 57, 54, 255)
    pieces = []

    def block(station, depth, height, color):
        center = world(np.mean(station), np.mean(depth), np.mean(height))
        transform = np.eye(4)
        transform[:3, :3] = [[AXIS[0], 0, OUT[0]], [0, 1, 0], [AXIS[1], 0, OUT[1]]]
        transform[:3, 3] = center - ORIGIN
        mesh = trimesh.creation.box(extents=[np.ptp(station), np.ptp(height), np.ptp(depth)],
                                    transform=transform)
        mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
        if not mesh.is_volume:
            raise ValueError('McLaughlin doorway component is not a closed positive-volume mesh')
        pieces.append(mesh)

    block(SPAN, (-.04, .23), (bottom, SILL), stone)
    for span in [(8.85, 9.12), (11.08, 11.35)]:
        block(span, (-.04, .18), (SILL, HEAD), stone)
    block(SPAN, (-.04, .20), (HEAD, 96.57), stone)
    block((8.81, 11.39), (-.04, .245), (96.57, 96.64), trim)
    for left, right in [(9.12, 10.088), (10.112, 11.08)]:
        block((left, right), (-.015, .065), (SILL, HEAD), bronze)
        block((left + .10, right - .10), (.063, .075), (SILL + .36, HEAD - .11), glass)
    return trimesh.util.concatenate(pieces)


def replay_mclaughlin_entry(place, geometry_manifest):
    """Apply the west door relief and trim only to a compatible packed place."""
    place = Path(place)
    if (geometry_manifest['meters_per_stud'] != SCALE or
        not np.allclose(geometry_manifest['assembled_origin_east_up_south_m'], ORIGIN, atol=1e-7, rtol=0)):
        raise ValueError('Unexpected McLaughlin assembly frame')
    conversion = place.with_name('conversion.json')
    prior = conversion.read_bytes()
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value = _value(payload['manifest'])
    metadata = json.loads(value.text)
    arrays = children_by_name(payload['Geometry'])
    if json.loads(prior) != {'place': place.name, **metadata} or metadata['metersPerStud'] != SCALE:
        raise ValueError('Native scale or conversion sidecar differs')
    host, = (row for row in metadata['meshes'] if row['node'] == WALL)
    if any(row['node'] == NODE for row in metadata['meshes']) or NODE in arrays:
        raise ValueError('McLaughlin west entry has already been applied')
    wall = as_mesh(decode(host, arrays))
    probes = world(np.tile(np.linspace(*SPAN, 9), 2), 0, np.repeat([SILL + .1, HEAD], 9))
    seam_gap = float(trimesh.proximity.closest_point(wall, probes)[1].max())
    if seam_gap > .015:
        raise ValueError(f'McLaughlin west wall plane changed: {seam_gap:.3f}m')
    ground = ground_at_entry(metadata, arrays)
    mesh = doorway(float(ground.min()) - .035)
    edits, trims = trim_edits(payload)
    _, _, geo, images, staged = preview_document('McLaughlin west doorway', SCALE)
    pack_node(np.eye(4), mesh, {'vertex_colors': mesh.visual.vertex_colors}, np.zeros(3),
              SCALE, geo, images, staged, NODE, TILE)
    row, = staged['meshes']
    blob = _native_blob(children_by_name(geo)[row['key']])
    row = {**row, 'key': NODE, 'walkable': False}
    _verify_mesh(row, blob, metadata)
    packed = (geometry_columns(row, blob)[0] + row['center']) * SCALE
    if not np.allclose(packed, mesh.triangles, atol=3e-5, rtol=0):
        raise ValueError('Packed McLaughlin doorway differs from authored triangles')
    put_bytes(payload['Geometry'], row['key'], blob)
    metadata['meshes'].append(row)
    metadata['triangles'] += row['faces']
    value.text = json.dumps(metadata, separators=(',', ':'), allow_nan=False)
    for target, recipe in edits:
        target.text = json.dumps(recipe, separators=(',', ':'), allow_nan=False)
    digest = _publish(place, tree, metadata, conversion, prior)
    return {
        'feature_id': FEATURE, 'edge_id': EDGE, 'host_node': WALL, 'mesh_id': NODE,
        'packed_faces': row['faces'], 'place_sha256': digest, 'shortened_base_modules': trims,
        'measurements_m': {'station_outer': SPAN, 'clear_opening_width': 1.96,
            'threshold_elevation': SILL, 'door_head_elevation': HEAD,
            'maximum_projection': .245, 'native_ground_range': [float(ground.min()), float(ground.max())],
            'maximum_wall_join_gap': seam_gap},
        'sources': {'photos': ['photo-reference/cf4fc51597cb50e1.jpg',
                               'accessibility-photos/b8b3b3782c758e9faa.jpg'],
                    'survey': 'build/wall-observability/primary_lidar.npz:w24025435-e0005'},
        'limitations': 'Threshold anchored to the survey cluster. Opening dimensions, material colors and relief depth are photo estimates. Closed visual doorway only, with the original collision retained.',
    }
