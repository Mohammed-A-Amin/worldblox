from pathlib import Path
import json
import numpy as np
import shapely
from audit_native_routes import furniture_free_geometry, tile_surfaces, sample_routes
from benchmark_native import load_place, once, read
from returns_fit import extract
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / 'ground-photo-campus-v19-verified'
WAYS = ('w1013176552', 'w221882733', 'w1013176591')
FLIGHTS = {'2021':'CA_AlamedaCo_3_2021', '2018':'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'}
BASE_HASH = 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'

def stats(surface, survey):
    error = np.abs(surface - survey)
    if not np.isfinite(error).any():
        return {"hits": 0, "mae_m": None, "p90_m": None}
    return {'hits': int(np.isfinite(error).sum()), 'mae_m': float(np.nanmean(error)),
            'p90_m': float(np.nanquantile(error, .9))}

def probe():
    source = once(BASE)
    assert checksum(source) == BASE_HASH
    manifest = read(BASE/'Rebuilt/geometry/manifest.json')
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    grid = Grid(manifest['bounds_wsen'])
    _, scenery, frozen = load_map(grid, Path('.cache/osm'), building_passages=True)
    assert frozen['responses_sha256'] == read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
    routes, all_xy = sample_routes(scenery)
    tiles = list(grid.tiles())
    owner = next(i for i, tile in enumerate(tiles) if tile.key == 'r04_c09')
    features = {}
    start = 0
    for f, n in routes:
        if f.id in WAYS:
            features[f.id] = (f, all_xy[start:start+n])
        start += n
    payload, _, blobs, _, _ = load_place(source)
    catalog = furniture_free_geometry(payload, blobs, origin, shapely.STRtree([t.polygon for t in tiles]))[owner]
    def mesh(rows):
        return tile_surfaces(rows, blobs, origin, payload['metersPerStud'])
    layers = {k:mesh(v) for k,v in catalog.items()}
    result = {}
    for way, (f, xy) in features.items():
        print(way, f.centerline.wkt, f.tags, flush=True)
        width = f.geometry.area/f.centerline.length
        core = f.centerline.buffer(.35*width, cap_style='flat').intersection(f.geometry)
        q = {k:mesh_heights(m,xy) for k,m in layers.items()}
        data = {'bounds_in_owner': bool(tiles[owner].polygon.covers(f.geometry)), 'tags':f.tags,
                'centerline':list(f.centerline.coords), 'width_m':width,
                'step_count':_stair_count(f),
                'survey':{}, 'probes':[]}
        for idx, coord in enumerate(xy):
            data['probes'].append({'station_m': float(f.centerline.project(shapely.Point(coord))),
                'east_south_m':coord.tolist(),
                **{k:float(v[idx]) if np.isfinite(v[idx]) else None for k,v in q.items()}})
        for year, flight in FLIGHTS.items():
            pts = extract(grid, core, flight, classes=(2,))
            np.save(ROOT/f'{way}-{year}.npy',pts)
            z = {k:(mesh_heights(m,pts[:,:2]) if m is not None else np.full(len(pts),np.nan)) for k,m in layers.items()}
            z['visible'] = np.fmax(z['ground'],z['route'])
            stations = shapely.line_locate_point(f.centerline,shapely.points(pts[:,:2]))
            data['survey'][year] = {'returns':len(pts), **{k:stats(v,pts[:,2]) for k,v in z.items()}}
            for probe in data['probes']:
                mask = (abs(stations-probe['station_m']) <= .75)
                probe[year] = {'returns':int(mask.sum()), 'median_m':float(np.median(pts[mask,2])) if mask.any() else None}
        result[way] = data
        print(data['survey'], flush=True)
        (ROOT/'observations.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result

if __name__ == '__main__':
    probe()
