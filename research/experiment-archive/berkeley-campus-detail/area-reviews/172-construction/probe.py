from pathlib import Path

import numpy as np
import shapely

from audit_native_routes import furniture_free_geometry, sample_routes, tile_surfaces
from benchmark_native import load_place, once, read
from returns_fit import extract
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / 'ground-photo-campus-v19-verified'
WAYS = ['w431122980', 'w1013182138', 'w1013182140', 'w1013182141']
FLIGHTS = {'2021': 'CA_AlamedaCo_3_2021', '2018': 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'}


def nullable(values):
    return np.where(np.isfinite(values), values, None).tolist()


def main():
    manifest = read(BASE / 'Rebuilt/geometry/manifest.json')
    grid = Grid(manifest['bounds_wsen'])
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    _, scenery, frozen = load_map(grid, Path('.cache/osm'), building_passages=True)
    assert frozen['responses_sha256'] == read(BASE / 'Rebuilt/geometry/sources.json')['map']['responses_sha256']
    source = once(BASE)
    sha = checksum(source)
    assert sha == 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
    payload, _, blobs, _, _ = load_place(source)
    tiles = list(grid.tiles())
    tile_index = shapely.STRtree([tile.polygon for tile in tiles])
    owner = next(i for i, tile in enumerate(tiles) if tile.key == 'r01_c07')
    catalogs = furniture_free_geometry(payload, blobs, origin, tile_index)
    catalog = catalogs[owner]
    audit = {row['way']: row for row in read(BASE/'V19 Route centerline audit.json')['routes']}
    scale = payload['metersPerStud']
    routes, xy = sample_routes(scenery)
    results = {}
    selected = np.concatenate([np.full(n, f.id in WAYS) for f,n in routes])
    selected_xy = xy[selected]
    global_levels = {k: np.full(len(selected_xy), np.nan) for k in ('ground', 'route')}
    point_ids, tile_ids = tile_index.query(shapely.points(selected_xy), predicate='intersects')
    for tile in np.unique(tile_ids):
        ids = point_ids[tile_ids == tile]
        for category, heights in global_levels.items():
            mesh = tile_surfaces(catalogs[tile][category], blobs, origin, scale)
            heights[ids] = np.fmax(heights[ids], mesh_heights(mesh, selected_xy[ids]))
    global_lookup = {tuple(p): i for i,p in enumerate(xy[selected])}
    start = 0
    for feature, count in routes:
        centers = xy[start:start+count]
        start += count
        if feature.id not in WAYS or feature.kind != 'steps':
            continue
        line = feature.centerline
        width = feature.geometry.area / line.length
        core = line.buffer(.35*width, cap_style='flat')
        def surface(rows):
            return tile_surfaces(rows, blobs, origin, scale)
        own = [r for r in catalog['route'] if feature.id in r['node']]
        other = [r for r in catalog['route'] if r not in own]
        print(feature.id, [r["node"] for r in own][:5], [r["node"] for r in other][:35], flush=True)
        ground_mesh, stair_mesh, other_mesh = map(surface, [catalog['ground'], own, other])
        def levels(points):
            return [mesh_heights(mesh, points) if mesh is not None else np.full(len(points), np.nan) for mesh in [ground_mesh, stair_mesh, other_mesh]]
        earth, stairs, overlapping = levels(centers)
        route = np.fmax(stairs, overlapping)
        buried = earth - route > .02
        idx = [global_lookup[tuple(p)] for p in centers]
        global_buried = global_levels["ground"][idx] - global_levels["route"][idx] > .02
        assert int(global_buried.sum()) == audit[feature.id]["buried_over_2cm"]
        contributions = {r["node"]: mesh_heights(surface([r]), centers) for r in catalog["route"]}
        contributions = {k:nullable(v) for k,v in contributions.items() if np.isfinite(v).any()}
        row = {'audit': audit[feature.id], 'step_count': _stair_count(feature), 'tags': feature.tags,
               'owner_covers': tiles[owner].polygon.covers(feature.geometry),
               'center_owner_mask': shapely.covers(tiles[owner].polygon, shapely.points(centers)).tolist(), 'global_buried':global_buried.tolist(), 'route_contributors': contributions,
               'line_xy': list(line.coords), 'width_m': width, 'own_tread_meshes': len(own),
               'station_columns': ['station_m','east_m','south_m','terrain_m','own_stair_m','other_route_m'],
               'stations': nullable(np.column_stack([shapely.line_locate_point(line, shapely.points(centers)),
                                              centers, earth, stairs, overlapping])),
               'surveys': {}}
        for year, flight in FLIGHTS.items():
            pts = extract(grid, core, flight, classes=(2,))
            pts = pts[shapely.covers(tiles[owner].polygon, shapely.points(pts[:,:2]))]
            np.save(ROOT/f'{feature.id}-{year}.npy', pts)
            if not len(pts):
                row['surveys'][year] = {'returns':0}
                continue
            ground, stair, adjacent = levels(pts[:,:2])
            visible = np.fmax(ground, np.fmax(stair, adjacent))
            station = shapely.line_locate_point(line, shapely.points(pts[:,:2]))
            fill = {'returns': len(pts), 'means_m': {}, 'per_buried_station': []}
            for label, heights in [('terrain',ground),('own_stair',stair),('other_route',adjacent),('visible',visible)]:
                valid = np.isfinite(heights)
                fill['means_m'][label] = {'hits':int(valid.sum()), 'mae':float(np.mean(abs(heights[valid]-pts[valid,2]))) if valid.any() else None}
            for s, x, z, *heights in np.array(row['stations'], dtype=float)[buried]:
                sel = abs(station - s) <= .5
                fill['per_buried_station'].append({
                    'station_m':s, 'returns':int(sel.sum()),
                    'observed_minus_model_m':{key: float(np.median(pts[sel,2]-values[sel]))
                        if sel.any() and np.isfinite(values[sel]).all() else None
                        for key, values in [('terrain',ground),('own_stair',stair),('other_route',adjacent),('visible',visible)]}})
            row['surveys'][year] = fill
        results[feature.id] = row
        print(feature.id, row['owner_covers'], row['step_count'], 'buried', global_buried.sum(), row['surveys'], flush=True)
    write_json(ROOT/'evidence.json', {'baseline':str(source.resolve()),'baseline_sha256':sha,'flights':FLIGHTS,'ways':results})


if __name__ == '__main__':
    main()
