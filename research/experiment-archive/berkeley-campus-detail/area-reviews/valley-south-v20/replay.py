"""Restore the photographed Valley Life Sciences south exterior staircase."""
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import children_by_name, geometry_columns, once
from native_doe_north_portico import _native_blob, _publish, _value, _verify_mesh
from native_surveyed_eaves import from_triangles
from surveyed_crossings import checksum
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_node, preview_document

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'ground-photo-campus-v20-verified'
HOST = 'r03_c02_r94099_0_0_0_building'
ORIGIN = np.array([783.0683062573597, 57., 405.1282866519269])
SCALE = .28
STEP_FRONT = 1.635
TREAD = .283
LEVELS = [74.99, 74.805, 74.646, 74.485, 74.336, 74.189, 74.063, 73.921,
          73.770, 73.619, 73.475, 73.323, 73.174, 73.025, 72.884, 72.738]
LAST = STEP_FRONT + TREAD * (len(LEVELS) - 1)
INPUTS = {
    HERE.parent / '36/valley-lu.jpg': '360a695b217561959cf873228f0d89cd0de32bafb5c3dd4ae93f43cba201e8d7',
    HERE / 'primary.npy': 'b069d033a1d29cee47c4d99a35c0039747d2282e93eb1cccc89e845aedaafb20',
    HERE / 'older.npy': '8a4371c48670e5015c86424822c823153070fe0e4df83053c0a7569abf33f999',
}
STONE = (174, 157, 138, 255)
TREAD_STONE = (193, 177, 158, 255)
STEEL = (102, 101, 97, 255)


def profile():
    edge = json.loads((HERE.parents[2] / 'wall-observability/edges.json').read_bytes())
    row = edge['features']['r94099-e0019']
    s, u, d = (np.asarray(row[k]) for k in ('start', 'axis', 'outward'))
    result = np.eye(4)
    result[:3, 0] = [u[0], 0, u[1]]
    result[:3, 2] = [d[0], 0, d[1]]
    result[:3, 3] = [s[0], 0, s[1]] - ORIGIN
    return result


def point_box(low, high, color):
    obj = trimesh.creation.box(np.subtract(high, low))
    obj.apply_translation((np.array(low) + high) / 2)
    obj.visual.vertex_colors = np.tile(color, (len(obj.vertices), 1))
    return obj


def rail(a, b, radius):
    obj = trimesh.creation.cylinder(radius=radius, segment=[a, b], sections=8)
    obj.visual.vertex_colors = np.tile(STEEL, (len(obj.vertices), 1))
    return obj


def stair_surface():
    stone, railing = [], []
    for level, height in enumerate(LEVELS):
        back = STEP_FRONT + TREAD * (level - 1) if level else -.13
        front = STEP_FRONT + TREAD * level
        # Five exposed bottom steps flare outward on both sides of the main run.
        flare = max(0, level - 10) * .30
        left, right = 46.75 - flare, 59.92 + flare
        if not level:
            left, right = 46.9, 59.7
        stone.append(point_box([left, 71.95, back], [right, height - .039, front], STONE))
        stone.append(point_box([left, height - .039, back], [right, height, front + .028], TREAD_STONE))
    # Join the observed station-dependent apron grade to the foot of the staircase.
    xs = [46.0, 49.5, 53.8, 58.6, 61.4]
    near = [72.85, 72.718, 72.64, 72.57, 72.44]
    far = [72.85, 72.70, 72.59, 72.53, 72.40]
    for i in range(len(xs)-1):
        x0, x1 = xs[i:i+2]
        v = np.array([[x0, near[i], LAST-.02], [x1, near[i+1], LAST-.02],
                      [x1, far[i+1], 6.48], [x0, far[i], 6.48]])
        underside = v.copy()
        underside[:,1] = 72.11
        box = trimesh.Trimesh(vertices=np.r_[v, underside], faces=[
            [0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
            [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]], process=False)
        box.visual.vertex_colors = np.tile(STONE, (len(box.vertices), 1))
        stone.append(box)
    stations = (47.45, 50.95, 55.85, 59.22)
    uprights = [(depth, height) for depth, height in (
        (.77, LEVELS[0]), (1.43, LEVELS[0]), (2.62, LEVELS[4]),
        (3.8, LEVELS[8]), (4.95, LEVELS[12]), (LAST + .03, 72.56))]
    for s in stations:
        for z, height in uprights:
            railing.append(rail([s, height - .018, z], [s, height + .90, z], .032))
        for (z0, y0), (z1, y1) in zip(uprights, uprights[1:]):
            railing.append(rail([s, y0 + .90, z0], [s, y1 + .90, z1], .036))
    return trimesh.util.concatenate(stone), trimesh.util.concatenate(railing)


def coords(row, blob, inverse):
    vertices = (geometry_columns(row, blob)[0] + row['center']) * SCALE
    return trimesh.transform_points(vertices.reshape(-1, 3), inverse).reshape(-1, 3, 3)


def rays(mesh, xs, zs, y=80):
    eyes = np.array([(x, y, z) for z in zs for x in xs])
    hit, ids, _ = mesh.ray.intersects_location(eyes, np.broadcast_to([0, -1, 0], eyes.shape), multiple_hits=False)
    values = np.full(len(eyes), np.nan)
    values[ids] = hit[:, 1]
    if not np.isfinite(values).all():
        raise ValueError('Missing native Valley stair or ground sample')
    return values.reshape(len(zs), len(xs))


def pack(mesh, name, transform, arrays, meta, walkable):
    _, _, geo, imgs, stage = preview_document(name, SCALE)
    pack_node(transform, mesh, {'vertex_colors': mesh.visual.vertex_colors},
              np.zeros(3), SCALE, geo, imgs, stage, name, None)
    row, = stage['meshes']
    blob = _native_blob(children_by_name(geo)[row['key']])
    row = {**row, 'key': name + '_1', 'walkable': walkable}
    if row['key'] in arrays:
        raise ValueError('Valley south stairs already present')
    _verify_mesh(row, blob, meta)
    return row, blob


def site_validation(meta, arrays, stair, inverse):
    allowed = {'_ground', '_concrete_', '_pavers_', '_footway_', '_steps_', '_stairs_'}
    geometry = []
    for row in meta['meshes']:
        name = row['node']
        if not name.startswith(('r03_c02_', 'r04_c02_', 'r03_c03_', 'r04_c03_')) or not any(x in name for x in allowed):
            continue
        faces = coords(row, _native_blob(arrays[row['key']]), inverse)
        keep = (faces.min(axis=1) < [62, 75.1, 6.5]).all(axis=1)
        keep &= (faces.max(axis=1) > [44, 71.8, -.2]).all(axis=1)
        if keep.any():
            geometry.append(faces[keep])
    ground = from_triangles(np.concatenate(geometry))
    x = np.linspace(49.5, 58.6, 15)
    depths = [.55] + [STEP_FRONT + (i+.5)*TREAD for i in range(len(LEVELS)-1)]
    before = rays(ground, x, depths)
    after = rays(stair, x, depths)
    expected = np.array(LEVELS).reshape(-1, 1)
    if np.max(np.abs(after - expected)) > .001 or np.max(before - after) > -.012:
        raise ValueError(f'Valley tread error {np.max(np.abs(after - expected)):.4f}, ground overlap {np.max(before - after):.4f}')
    meeting = np.maximum(rays(stair, x, [LAST+.06])[0], rays(ground, x, [LAST+.06])[0])
    ground_to_step = after[-1] - meeting
    edge_lip = rays(stair, x, [6.47])[0] - rays(ground, x, [6.49])[0]
    if np.max(np.abs(edge_lip)) > .20:
        raise ValueError(f'Valley native apron-to-grade seam exceeds 20cm: {edge_lip}')
    if not np.all((ground_to_step > -.025) & (ground_to_step < .25)):
        raise ValueError(f'Valley native approach discontinuity: {ground_to_step}')
    return {'native_tread_samples': int(after.size),
            'bottom_first_rise_range_m': [float(ground_to_step.min()), float(ground_to_step.max())],
            'outer_apron_max_absolute_lip_m': float(np.max(np.abs(edge_lip))),
            'baseline_threshold_center_m': float(before[0, len(x)//2]),
            'new_threshold_m': LEVELS[0]}


def survey_validation(stair):
    output = []
    for folder in ('primary', 'older'):
        s, y, d = np.load(HERE / (folder+'.npy'))[:, :3].T
        keep = (s > 47.6) & (s < 59.0) & (d > .43) & (d < LAST - .035)
        keep &= (y > 72.31) & (y < 75.13)
        points = np.c_[s[keep], y[keep], d[keep]]
        errors = trimesh.proximity.closest_point(stair, points)[1]
        mean = float(errors.mean())
        if len(points) < 60 or mean > .11:
            raise ValueError(f'Valley {folder} stair residual failed: {len(points)}, {mean}')
        output.append({'survey': folder, 'returns': len(points), 'packed_surface_mean_m': mean,
                       'packed_surface_p95_m': float(np.quantile(errors,.95))})
    return output


def replay(place, manifest):
    if manifest['meters_per_stud'] != SCALE or not np.array_equal(manifest['assembled_origin_east_up_south_m'], ORIGIN):
        raise ValueError('Valley stairs require original Berkeley assembly frame')
    for path, digest in INPUTS.items():
        if checksum(path) != digest:
            raise ValueError(f'Changed Valley ground-photo or survey source: {path}')
    transform = profile()
    inverse = np.linalg.inv(transform)
    package = ET.parse(place)
    storage = children_by_name(package.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value = _value(payload['manifest'])
    meta = json.loads(value.text)
    conversion = place.with_name('conversion.json')
    prior = conversion.read_bytes()
    if json.loads(prior) != {'place': place.name, **meta} or meta['metersPerStud'] != SCALE:
        raise ValueError('Valley current conversion differs from native payload')
    arrays = children_by_name(payload['Geometry'])
    rows = {r['node']: r for r in meta['meshes']}
    if not {HOST + '-wall-finish', 'Collision-' + HOST} <= rows.keys():
        raise ValueError('Original Valley host wall missing')
    stone, rails = stair_surface()
    parts = [pack(mesh, f'r03_c02_valley_south_{label}', transform, arrays, meta, walk)
             for label,mesh,walk in (('stone_steps',stone,True),('railings',rails,False))]
    readback = from_triangles(coords(*parts[0], inverse))
    site = site_validation(meta, arrays, readback, inverse)
    scans = survey_validation(readback)
    ids = []
    for row, blob in parts:
        put_bytes(payload['Geometry'], row['key'], blob)
        ids.append(row['node'])
        meta['meshes'].append(row)
        meta['triangles'] += row['faces']
    value.text = json.dumps(meta, separators=(',',':'), allow_nan=False)
    digest = _publish(place, package, meta, conversion, prior)
    return {'place_sha256': digest, 'nodes': ids, 'new_triangles': sum(r['faces'] for r,_ in parts),
            'site': site, 'surveys': scans, 'stairs': len(LEVELS)-1,'rail_lines':4,
            'sources': ['https://commons.wikimedia.org/wiki/File:Exterior_of_the_Valley_Life_Sciences_Building_dllu.jpg',
                        'https://newspack-berkeleyside-cityside.s3.amazonaws.com/wp-content/uploads/2018/06/2018-06-12-Item-48-Landmarks-Preservation-Commission.pdf#page=16'],
            'limits': 'Current south doors, lateral landscape walls and semicircular plaza remain outside this scope. Observed railing layout and flared stair form use approximate member sizes and offsets. The 2018 scan is held out from the primary-tread fit.'}


if __name__ == '__main__':
    source = once(BASE)
    output = HERE / 'native-preview'
    output.mkdir(exist_ok=True)
    place = output / source.name
    shutil.copy2(source, place)
    shutil.copy2(source.with_name('conversion.json'), place.with_name('conversion.json'))
    receipt = replay(place, json.loads((BASE/'Rebuilt/geometry/manifest.json').read_bytes()))
    (output/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    spec = {'baseline':str(source), 'patch':str(place), 'patch_sha256':receipt['place_sha256'],
            'key':'valley-life-sciences-south-entrance-steps',
            'nodes':'^(?:'+'|'.join(map(re.escape,receipt['nodes']))+')$'}
    (output/'merge-spec.json').write_text(json.dumps(spec, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))
