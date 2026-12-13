"""From repo root: PYTHONPATH=. python PATH/spatial_join.py --cache /tmp/wb-review25."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from shapely import make_valid, transform, union_all
from shapely.geometry import Point, Polygon, mapping, shape
from shapely.strtree import STRtree

from basemap import basemap_polygons
from worldblox.grid import Grid
from worldblox.mapdata import _surface_candidate, parse_map_objects

SOURCE = 'https://services8.arcgis.com/xO7xc7eouQslhc8a/arcgis/rest/services'
LAYERS = {'FS_Buildings': 0, 'ccBuildings': 32}
FIELDS = 'OBJECTID,GISID,CAAN,BuildingLongName,BuildingShortName,Address,YearBuilt,Underground'
NATIVE = Path('build/berkeley-native-p516/Rebuilt/geometry')
DETAIL = Path('build/berkeley-campus-detail')
OUTPUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def pinned_objects(sources):
    wanted = set(sources.values())
    objects = {}
    # Load the primary map first. Relation halo records only fill gaps.
    response_paths = {}
    for path in Path('.cache/osm').glob('*.json'):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in wanted:
            response_paths[digest] = path
    for url, digest in sorted(sources.items()):
        for obj in read(response_paths[digest])['elements']:
            objects.setdefault((obj['type'], obj['id']), obj)
    return objects, {digest: str(path) for digest, path in response_paths.items()}


def main(cache):
    manifest = read(NATIVE / 'manifest.json')
    map_meta = read(NATIVE / 'sources.json')['map']
    sources = map_meta['responses_sha256']
    grid = Grid(manifest['bounds_wsen'], manifest['tile_size_m'])
    assignments = read(DETAIL / 'area-reviews/assignments.json')
    tiles = {tile.key: tile.polygon for tile in grid.tiles()}
    assigned_tiles = [tile for group in assignments for tile in group['tiles']]
    assert len(assigned_tiles) == len(set(assigned_tiles)) == 66
    assert set(assigned_tiles) == set(tiles) == {t['id'] for t in manifest['tiles']}

    features = {feature['id']: feature for feature in manifest['features']}
    assigned_ids = [fid for group in assignments for fid in group['building_ids']]
    assert len(features) == len(assigned_ids) == len(set(assigned_ids)) == 400
    assert set(assigned_ids) == set(features)
    objects, response_paths = pinned_objects(sources)
    relations = [obj for (kind, _), obj in objects.items()
                 if kind == 'relation' and _surface_candidate(obj.get('tags', {}), building_passages=True)]
    buildings, _, parsed = parse_map_objects(
        grid, objects, sources, relations, path_entries=True, building_passages=True
    )
    assert len(buildings) == map_meta['buildings_after_part_resolution']
    assert parsed['building_parent_ids'] == map_meta['building_parent_ids']
    parent_ids = map_meta['building_parent_ids']
    parts = defaultdict(list)
    tags_by_parent = defaultdict(set)
    building_rows = []
    for fid, geom, tags in buildings:
        if fid not in features:
            continue
        parent = parent_ids.get(fid, fid)
        geom = geom.intersection(grid.polygon)
        parts[parent].append(geom)
        if tags.get('name'):
            tags_by_parent[parent].add(tags['name'])
        building_rows.append({'id': fid, 'parent': parent, 'name': features[fid]['name'],
                              'tile': features[fid]['owner'], 'building': tags.get('building'),
                              'building_part': tags.get('building:part')})
    assert len(building_rows) == 400 and len(parts) == 361
    parent_keys = sorted(parts)
    parent_shapes = [union_all(parts[key]) for key in parent_keys]
    native = union_all(parent_shapes)
    index = STRtree(parent_shapes)
    result = {}
    buffered_native = native.buffer(2)
    candidates = []

    for layer, number in LAYERS.items():
        params = dict(f='geojson', where='1=1', outFields=FIELDS, geometryType='esriGeometryEnvelope',
                      geometry=','.join(map(str, manifest['bounds_wsen'])), inSR=4326, outSR=4326,
                      spatialRel='esriSpatialRelIntersects')
        query = f'{SOURCE}/{layer}/FeatureServer/{number}/query?{urlencode(params)}'
        path = cache / f'{layer}.geojson'
        if not path.exists():
            path.write_bytes(urlopen(query, timeout=35).read())
        source_data = read(path)
        assert source_data['type'] == 'FeatureCollection' and not source_data.get('exceededTransferLimit')
        rows = []
        for record in source_data['features']:
            props = record['properties']
            geom = make_valid(transform(shape(record['geometry']), grid.project, interleaved=False))
            clipped = geom.intersection(grid.polygon)
            if clipped.area == 0:
                continue
            area = clipped.area
            i = int(index.query_nearest(clipped, all_matches=False)[0])
            intersections = sorted(
                ((parent_keys[j], clipped.intersection(parent_shapes[j]).area)
                 for j in index.query(clipped, predicate='intersects')),
                key=lambda pair: -pair[1],
            )
            lon, lat = grid.lonlat(clipped.centroid.x, clipped.centroid.y)
            exact = clipped.intersection(native).area / area
            tolerant = clipped.intersection(buffered_native).area / area
            nearest = intersections[0][0] if intersections and intersections[0][1] > 0 else parent_keys[i]
            row = {
                'object_id': props['OBJECTID'], 'gisid': props['GISID'], 'caan': props['CAAN'],
                'name': props['BuildingLongName'], 'short_name': props['BuildingShortName'],
                'address': props['Address'], 'year_built': props['YearBuilt'], 'underground': props['Underground'],
                'longitude': round(float(lon), 7), 'latitude': round(float(lat), 7),
                'area_m2_in_grid': round(area, 2), 'fraction_in_grid': round(area / geom.area, 5),
                'tiles': [key for key, box in tiles.items() if clipped.intersection(box).area > 0],
                'covered': round(exact, 6), 'covered_with_2m_tolerance': round(tolerant, 6),
                'distance_to_native_m': round(clipped.distance(native), 3), 'nearest_or_max_overlap_parent': nearest,
                'nearest_or_max_overlap_names': sorted(tags_by_parent[nearest]),
                'overlapping_parent_areas_m2': [(key, round(a, 3)) for key, a in intersections if a > 0],
            }
            rows.append(row)
            if tolerant < 0.85:
                candidates.append({'type': 'Feature', 'properties': {'layer': layer, **row},
                                   'geometry': mapping(transform(clipped, grid.lonlat, interleaved=False))})
        result[layer] = {'query': query, 'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                         'source_count': len(source_data['features']), 'rows': sorted(rows, key=lambda r: r['object_id'])}
    basemap, tile_receipts = basemap_polygons(grid, cache)
    basemap_rows = []
    for layer, geom, labels in basemap:
        fitted = geom.intersection(buffered_native).area / geom.area
        lon, lat = grid.lonlat(geom.centroid.x, geom.centroid.y)
        row = {
            'layer': layer, 'labels': labels, 'longitude': round(float(lon), 7),
            'latitude': round(float(lat), 7), 'area_m2_in_grid': round(geom.area, 2),
            'covered': round(geom.intersection(native).area / geom.area, 6),
            'covered_with_2m_tolerance': round(fitted, 6),
            'distance_to_native_m': round(geom.distance(native), 3),
            'tiles': [key for key, box in tiles.items() if geom.intersection(box).area > 0],
        }
        basemap_rows.append(row)
        if fitted < 0.85:
            candidates.append({'type': 'Feature', 'properties': row,
                               'geometry': mapping(transform(geom, grid.lonlat, interleaved=False))})
    directory_rows = []
    directory_path = OUTPUT / 'directory-points.json'
    if directory_path.exists():
        for record in read(directory_path):
            if not record.get('lat_lon'):
                continue
            lat, lon = record['lat_lon']
            point = Point(*grid.project(lon, lat))
            if not grid.polygon.covers(point):
                continue
            i = int(index.query_nearest(point, all_matches=False)[0])
            directory_rows.append({
                'title': record['title'], 'page': record['page'], 'latitude': lat,
                'longitude': lon, 'nearest_parent': parent_keys[i],
                'nearest_names': sorted(tags_by_parent[parent_keys[i]]),
                'distance_m': round(point.distance(native), 3),
            })
    # Approximate design polygon, georeferenced to street and bleacher controls in review.json.
    concept = Polygon([(-122.2655986, 37.8682374), (-122.2655535, 37.8680399),
                       (-122.2657468, 37.8680122), (-122.2657919, 37.8682096)])
    concept_m = transform(concept, grid.project, interleaved=False)
    in_grid = concept_m.intersection(grid.polygon)
    concept_result = {'area_m2': round(concept_m.area, 2), 'in_grid_m2': round(in_grid.area, 2),
                      'overlap_native_m2': round(in_grid.intersection(native).area, 3),
                      'distance_to_native_m': round(in_grid.distance(native), 3),
                      'tiles': [key for key, box in tiles.items() if in_grid.intersection(box).area > 0]}
    receipt = {'directory_control': directory_rows, 'banatao_design_control': concept_result, 'basemap': {'tile_response_sha256': tile_receipts, 'rows': basemap_rows}, 'tiles': assigned_tiles, 'pinned_osm_files': response_paths,
               'parsed_feature_count': len(buildings), 'frozen_features': building_rows,
               'frozen_parent_count': len(parts), 'layers': result}
    (OUTPUT / 'join-results.json').write_text(json.dumps(receipt, indent=2) + '\n')
    (OUTPUT / 'candidate-footprints.geojson').write_text(json.dumps(
        {'type': 'FeatureCollection', 'features': candidates}, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    main(args.cache)
