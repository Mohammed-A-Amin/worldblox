from pathlib import Path
import json
import numpy as np
import shapely
from audit_native_routes import furniture_free_geometry, tile_surfaces, sample_routes
from benchmark_native import load_place, once, read
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count
from returns_fit import extract

out = Path(__file__).parent
root = out.parent.parent / 'ground-photo-campus-v21-verified'
manifest = read(root/'Rebuilt/geometry/manifest.json')
origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
grid = Grid(manifest['bounds_wsen'])
_, scenery, frozen = load_map(grid, Path('.cache/osm'), building_passages=True)
assert frozen['responses_sha256'] == read(root/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
routes, stations = sample_routes(scenery)
targets = {}
offset = 0
for feature, count in routes:
    if feature.id in {'w1033362951'}:
        targets[feature.id] = (feature, stations[offset:offset + count])
    offset += count
tiles = list(grid.tiles())
owner, = [i for i, tile in enumerate(tiles) if tile.key == 'r00_c07']
flights = ('CA_AlamedaCo_3_2021', 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')
surveys = {}
for way, (feature, xy) in targets.items():
    assert tiles[owner].polygon.covers(feature.geometry)
    core = feature.centerline.buffer(.35 * feature.geometry.area / feature.centerline.length, cap_style='flat')
    print(way, feature.centerline.wkt, _stair_count(feature), flush=True)
    for flight in flights:
        points = extract(grid, core, flight, classes=(2,))
        surveys[way, flight] = points
        print(way, flight, len(points), flush=True)
payload, _, blobs, _, _ = load_place(once(root))
scale = payload['metersPerStud']
catalog = furniture_free_geometry(payload, blobs, origin, shapely.STRtree([t.polygon for t in tiles]))[owner]
results = {}
for way, (feature, xy) in targets.items():
    selected = {}
    for layer, infos in catalog.items():
        selected[layer] = []
        for info in infos:
            mesh = tile_surfaces([info], blobs, origin, scale)
            if shapely.box(*mesh.bounds[0,[0,2]], *mesh.bounds[1,[0,2]]).intersects(feature.geometry):
                selected[layer].append((info['node'], mesh))
    def parts(layer, locations):
        return {f'{node}:{idx}': mesh_heights(mesh, locations) for idx, (node, mesh) in enumerate(selected[layer])}
    def envelope(layers):
        return np.fmax.reduce(list(layers.values()))
    ground_parts, route_parts = (parts(layer, xy) for layer in ('ground', 'route'))
    ground, route = envelope(ground_parts), envelope(route_parts)
    data = {'centerline': feature.centerline.wkt, 'estimated_baseline_step_count': _stair_count(feature),
            'positions': len(xy), 'buried_over_2cm': int((route-ground < -.02).sum()),
            'station_readback': [{'xz': p.tolist(), 'route_m': r, 'ground_m': g,
                'route_hits': {key: values[i] for key, values in route_parts.items() if np.isfinite(values[i])},
                'ground_hits': {key: values[i] for key, values in ground_parts.items() if np.isfinite(values[i])}}
                for i,(p,r,g) in enumerate(zip(xy,route,ground))], 'surveys': {}}
    burial = ground - route
    data['burial_range_m'] = [float(burial.min()), float(burial.max())]
    for flight in flights:
        points = surveys[way, flight]
        sr, sg = (envelope(parts(layer, points[:,:2])) for layer in ('route', 'ground'))
        station = shapely.line_locate_point(feature.centerline, shapely.points(points[:,:2]))
        np.savez_compressed(out/f'{way}-{flight}.npz', points=points, station=station, route=sr, ground=sg)
        buried = sr < sg - .02
        groups = {'all': np.ones(len(points), dtype=bool), 'buried': buried}
        record = {}
        for name, mask in groups.items():
            z = points[:,2][mask]
            entry = {'points': len(z)}
            for key, surface in [('route',sr),('terrain',sg),('visible',np.fmax(sr,sg))]:
                errors = (surface[mask] - z)
                errors = errors[np.isfinite(errors)]
                entry[key] = {'matched': len(errors), 'mae_m': float(np.mean(abs(errors))) if len(errors) else None,
                              'median_signed_m': float(np.median(errors)) if len(errors) else None}
            record[name] = entry
        bands = []
        for start in range(0, 10, 2):
            mask = buried & (station >= start) & (station < start + 2)
            if not mask.any():
                continue
            z = points[mask, 2]
            bands.append({
                'station_range_m': [start, min(start + 2, feature.centerline.length)],
                'buried_returns': int(mask.sum()),
                'survey_median_navd88_m': float(np.median(z)),
                'route_mae_m': float(np.mean(abs(sr[mask] - z))),
                'terrain_mae_m': float(np.mean(abs(sg[mask] - z))),
            })
        record['buried_station_bands'] = bands
        data['surveys'][flight] = record
    results[way] = data
    print(way, data['buried_over_2cm'], data['surveys'], flush=True)
(out/'survey-readback.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
