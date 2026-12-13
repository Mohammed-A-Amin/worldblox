"""Read the V19 packed stairs, neighboring paving and terrain at survey coordinates."""
from pathlib import Path

import numpy as np
import shapely

from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import load_place, once, read
from returns_fit import extract
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count

DEST = Path(__file__).parent
BASE = DEST.parents[1] / 'ground-photo-campus-v19-verified'
WAY = 'w1013176555'
TILE = 'r03_c09'
FLIGHTS = ('CA_AlamedaCo_3_2021', 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')

def main():
    manifest = read(BASE/'Rebuilt/geometry/manifest.json')
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    grid = Grid(manifest['bounds_wsen'])
    _, scenery, source = load_map(grid, Path('.cache/osm'), building_passages=True)
    assert source['responses_sha256'] == read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
    feature = next(f for f in scenery.features if f.id == WAY and f.kind == 'steps')
    line = feature.centerline
    width = feature.geometry.area / line.length
    count = _stair_count(feature)
    print(feature.tags, line.wkt, width, count, flush=True)
    source_place = once(BASE)
    digest = checksum(source_place)
    print(source_place, digest, flush=True)
    assert digest == 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
    payload, _, blobs, _, _ = load_place(source_place)
    tiles = list(grid.tiles())
    owner, = [i for i, tile in enumerate(tiles) if tile.polygon.covers(feature.geometry)]
    assert tiles[owner].key == TILE
    scale = payload['metersPerStud']
    catalog = furniture_free_geometry(payload, blobs, origin, shapely.STRtree([t.polygon for t in tiles]))[owner]
    stations = np.arange(1., line.length, 2.)
    centers = shapely.get_coordinates(shapely.line_interpolate_point(line, stations))
    mids = shapely.get_coordinates(shapely.line_interpolate_point(line,(np.arange(count)+.5)/count, normalized=True))
    meshes = {r['node']+':'+str(r['chunk']): tile_surfaces([r], blobs, origin, scale)
              for layer in catalog.values() for r in layer}
    source_names = list(meshes)
    for name in source_names:
        h = mesh_heights(meshes[name], centers)
        if np.isfinite(h).any():
            print(name, np.round(h,3), flush=True)
    nearby = [(f.id, f.kind, f.tags.get('highway'), round(f.geometry.intersection(feature.geometry).area,3))
              for f in scenery.features if f.id != WAY and f.kind in {'steps','road','bridge'}
              and f.geometry.intersects(feature.geometry)]
    print('adjacent overlaps', nearby, flush=True)
    parents = {k: tile_surfaces(catalog[k], blobs, origin, scale) for k in ('route','ground')}
    print('tread center heights:', np.round(mesh_heights(parents['route'],mids),3),flush=True)
    for year, flight in zip((2021,2018),FLIGHTS):
        for label, polygon in [('core',line.buffer(.35*width,cap_style='flat')),
                               ('footprint',feature.geometry),('nearby',line.buffer(10))]:
            pts = extract(grid, polygon, flight, classes=(2,))
            print(year,label,len(pts),flush=True)
            if len(pts) and label == 'core':
                np.save(DEST/f'{year}-core.npy',pts)
                r,g = [mesh_heights(parents[k],pts[:,:2]) for k in ('route','ground')]
                station = shapely.line_locate_point(line, shapely.points(pts[:,:2]), normalized=True)
                supported = (station*count).astype(int)>=2
                print('2021 matched P441 subset', supported.sum(), [
                    [label, np.mean(abs(y[supported]-pts[supported,2])),
                     np.quantile(abs(y[supported]-pts[supported,2]),.9)]
                    for label,y in [('route',r),('ground',g),('visible',np.fmax(r,g))]
                ],flush=True)
                for key, y in [('route',r),('ground',g),('visible',np.fmax(r,g))]:
                    err=abs(y-pts[:,2])
                    print(year,key,np.isfinite(err).sum(),np.nanmean(err),np.nanquantile(err,.9),flush=True)

if __name__ == '__main__':
    main()
