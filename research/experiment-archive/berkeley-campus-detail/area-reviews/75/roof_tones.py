"""Measure stable roof colors using the interior of the packed roof surfaces."""
from collections import defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Transformer
import rasterio
import shapely
import trimesh
from shapely.geometry import Polygon

from benchmark_native import children_by_name, geometry_columns, once, read
from native_doe_north_portico import _native_blob, _publish, _value
from surveyed_crossings import checksum
from worldblox.architectural_materials import metric_uv, physical_material
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.studio import put_bytes
from worldblox.studio_preview import material_maps, pack_corners

HERTZ = 'w24024671'
MATERIAL_EVIDENCE = 'https://digicoll.lib.berkeley.edu/record/265182/files/berkeley_space_plan_v2_3.pdf#page=35'
MEMBRANE = '2d34cdd8662fad5e289e14fb726790d1cf79dac6aafc1986c0bc965f1721376d'
NAIP = Path('.cache/worldblox/survey/raw/naip-2022/24e46ae809798600/rgba-nir.tif')
ROOF = re.compile(r'^r\d+_c\d+_([wr]\d+)_.+_building-roof-finish$')


def package(place):
    tree = ET.parse(place)
    storage = children_by_name(tree.getroot())['ReplicatedStorage']
    payload = children_by_name(children_by_name(storage)['WorldbloxPreview'])
    value = _value(payload['manifest'])
    return tree, payload, value, json.loads(value.text)


def roofs(meta):
    by_id = defaultdict(list)
    for info in meta['meshes']:
        match = ROOF.match(info['node'])
        if match:
            by_id[match[1]].append(info)
    return by_id


def roof_plan(chunks, arrays, origin):
    faces = []
    for info in chunks:
        positions = geometry_columns(info, _native_blob(arrays[info['key']]))[0]
        xyz = (positions.astype(float) + info['center']) * .28 + origin
        for triangle in xyz[:, :, [0, 2]]:
            poly = Polygon(triangle)
            if poly.area > 1e-6:
                faces.append(poly)
    return shapely.union_all(faces, grid_size=.001)


def clean_samples(poly, grid, dataset, rgba, transform):
    if poly.is_empty:
        return None
    xmin, zmin, xmax, zmax = poly.bounds
    x, z = np.meshgrid(np.arange(np.ceil(xmin), xmax), np.arange(np.ceil(zmin), zmax))
    x, z = x.ravel(), z.ravel()
    inside = shapely.contains_xy(poly, x, z)
    x, z = x[inside], z[inside]
    if len(x) < 40:
        return None
    longitude, latitude = grid.lonlat(x, z)
    row, col = rasterio.transform.rowcol(dataset.transform, *transform.transform(longitude, latitude))
    row, col = np.asarray(row), np.asarray(col)
    covered = (row >= 0) & (row < dataset.height) & (col >= 0) & (col < dataset.width)
    if not covered.all():
        return None
    rgbn = rgba[:, row, col].T.astype(float)
    ndvi = (rgbn[:, 3] - rgbn[:, 0]) / np.maximum(1., rgbn[:, 3] + rgbn[:, 0])
    rgb = rgbn[:, :3]
    clear = (ndvi < .22) & (rgb.mean(axis=1) > 56) & (rgb.max(axis=1) < 247)
    if clear.sum() < 40 or clear.mean() < .68:
        return None
    return rgb[clear], ((x[clear] // 3 + z[clear] // 3) % 2).astype(bool), len(x)


def observation(samples):
    rgb, test, sampled = samples
    red, green, blue = rgb.T
    warm = (red-green >= 14) & (green-blue >= 3) & ((red-blue) >= 28)
    if test.sum() < 15 or (~test).sum() < 15:
        return None
    if min(warm[test].mean(), warm[~test].mean()) < .84:
        return None
    median_train = np.median(rgb[~test], axis=0)
    median_test = np.median(rgb[test], axis=0)
    if np.max(np.abs(median_train - median_test)) > 10:
        return None
    return {'train_rgb': median_train.tolist(), 'held_rgb': median_test.tolist(),
            'warm_fraction': [float(warm[~test].mean()), float(warm[test].mean())],
            'clean_cells': len(rgb), 'cells': sampled}


def measure(build):
    manifest = read(build / 'Rebuilt/geometry/manifest.json')
    grid = Grid(manifest['bounds_wsen'], manifest['tile_size_m'])
    osm, _, _ = load_map(grid, Path('.cache/osm'), building_passages=True)
    tags = {fid: row for fid, _, row in osm}
    features = {row['id']: row for row in manifest['features']}
    place = once(build)
    _, payload, _, meta = package(place)
    arrays = children_by_name(payload['Geometry'])
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    changed = []
    with rasterio.open(NAIP) as raster:
        rgba = raster.read()
        transform = Transformer.from_crs('EPSG:4326', raster.crs, always_xy=True)
        for fid, chunks in roofs(meta).items():
            if fid not in tags or fid not in features:
                continue
            row = tags[fid]
            feature = features[fid]
            if any(row.get(key) for key in ('roof:material', 'roof:colour', 'roof:color')):
                continue
            if any(p.get('surface_predates_building') for p in feature['pieces']):
                continue
            dates = [row.get(key, '') for key in ('start_date', 'building:date')]
            if any('202' in date and any(str(y) in date for y in range(2021, 2030)) for date in dates):
                continue
            if any(info['maps'].get('ColorMap') != MEMBRANE for info in chunks):
                continue
            plan = roof_plan(chunks, arrays, origin).buffer(-2.0)
            samples = clean_samples(plan, grid, raster, rgba, transform)
            fit = observation(samples) if samples is not None else None
            if fit is not None:
                changed.append({'id': fid, 'name': feature['name'], 'nodes': [info['node'] for info in chunks], **fit})
    return {'input_place_sha256': checksum(place), 'raster_sha256': checksum(NAIP),
            'raster_source': 'https://data.ca.gov/@california-department-of-fish-and-wildlife/naip-2022-4-band-60cm-california',
            'source_observed': '2022-05-18', 'candidates': changed}


def apply(build, receipt):
    place = once(build)
    conversion = place.with_name('conversion.json')
    prior_conversion = conversion.read_bytes()
    source_sha = checksum(place)
    tree, payload, value, meta = package(place)
    if json.loads(prior_conversion) != {'place': place.name, **meta}:
        raise ValueError('Roof color build does not match its native sidecar')
    chunks_by_id = roofs(meta)
    arrays = children_by_name(payload['Geometry'])
    images = children_by_name(payload['Images'])
    origin = np.array(read(build / 'Rebuilt/geometry/manifest.json')['assembled_origin_east_up_south_m'])
    width, height = meta['images'][MEMBRANE]
    raw = _native_blob(images[MEMBRANE])
    old_rgb = np.frombuffer(raw, np.uint8).reshape(height, width, 4)
    old_center = np.median(old_rgb[:, :, :3], axis=(0, 1))
    material = physical_material('clay_tile', facade_detail=True)
    if len(receipt['candidates']) != 1 or receipt['candidates'][0]['id'] != HERTZ:
        raise ValueError('Hertz material replay requires one matching building and its verified tile finish')
    candidate, = receipt['candidates']
    chunks = chunks_by_id[HERTZ]
    if ([info['node'] for info in chunks] != candidate['nodes']
            or any(info['maps']['ColorMap'] != MEMBRANE for info in chunks)):
        raise ValueError('Hertz roof layout or generic color has changed')
    target = np.rint(np.array(candidate['train_rgb']) / 4) * 4
    held = np.array(candidate['held_rgb'])
    clay = np.asarray(material.baseColorTexture.convert('RGBA'))
    tint = clay.copy()
    clay_center = np.median(clay[:, :, :3], axis=(0, 1))
    tint[:, :, :3] = np.clip(clay[:, :, :3].astype(float) - clay_center + target, 0, 255)
    tint_bytes = tint.tobytes()
    digest = sha256(str((clay.shape[1], clay.shape[0])).encode() + tint_bytes).hexdigest()
    maps = material_maps(material, payload['Images'], meta)
    if digest not in meta['images']:
        put_bytes(payload['Images'], digest, tint_bytes)
        meta['images'][digest] = [clay.shape[1], clay.shape[0]]
    maps['ColorMap'] = digest
    position_reference = {}
    for info in chunks:
        key = info['key']
        old_blob = _native_blob(arrays[key])
        corners = geometry_columns(info, old_blob)
        positions = corners[0]
        xyz = (positions.astype(float) + info['center']) * .28 + origin
        roof = trimesh.Trimesh(vertices=xyz.reshape(-1, 3),
                               faces=np.arange(xyz.size // 3).reshape(-1, 3), process=False)
        tiled = metric_uv(roof, 'clay_tile', facade_detail=True)
        corners[2] = tiled.visual.uv.reshape(-1, 3, 2)
        blob, counts = pack_corners([(data, '<f4') for data in corners])
        position_reference[key] = positions
        np.testing.assert_array_equal(geometry_columns({**info, 'counts': counts}, blob)[0], positions)
        payload['Geometry'].remove(arrays[key])
        put_bytes(payload['Geometry'], key, blob)
        info.update(maps=maps, counts=counts)
    candidate['color_map'] = digest
    candidate['material_source'] = MATERIAL_EVIDENCE
    candidate['material'] = 'Spanish clay tile'
    candidate['photo_source'] = 'https://www.berkeley.edu/wp-content/uploads/2024/04/hertz.jpg'
    candidate['held_rgb_error_before_after'] = [float(np.linalg.norm(held - color)) for color in (old_center, target)]
    if candidate['held_rgb_error_before_after'][1] >= candidate['held_rgb_error_before_after'][0]:
        raise ValueError('Hertz roof RGB fit failed the held image samples')
    value.text = json.dumps(meta, separators=(',', ':'), allow_nan=False)
    output_sha = _publish(place, tree, meta, conversion, prior_conversion)
    _, reopened, _, packed = package(place)
    new_images = children_by_name(reopened['Images'])
    if packed != meta or _native_blob(new_images[digest]) != tint_bytes:
        raise ValueError('Packed roof color map did not survive native readback')
    reopened_arrays = children_by_name(reopened['Geometry'])
    for info in roofs(packed)[HERTZ]:
        key = info['key']
        np.testing.assert_array_equal(geometry_columns(info, _native_blob(reopened_arrays[key]))[0],
                                      position_reference[key])
    return {**receipt, 'input_place_sha256': source_sha, 'place_sha256': output_sha,
            'measurement_source_place_sha256': receipt['input_place_sha256'],
            'limitations': 'Original procedural Spanish tile material at metric scale, colored using dated aerial samples. Individual tile accents are estimated.'}



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if args.apply:
        write_json(args.receipt, apply(args.stage, read(args.receipt)))
    else:
        write_json(args.receipt, measure(args.stage))
