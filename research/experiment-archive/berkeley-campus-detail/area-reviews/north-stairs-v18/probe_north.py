from pathlib import Path

from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import load_place, once, read
import numpy as np
import shapely
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count
from returns_fit import extract

root = Path('build/berkeley-campus-detail/ground-photo-campus-v18-verified')
manifest = read(root/'Rebuilt/geometry/manifest.json')
origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
grid = Grid(manifest['bounds_wsen'])
_, scenery, _ = load_map(grid, Path('.cache/osm'), building_passages=True)
feature = next(f for f in scenery.features if f.id=='w1013176568' and f.kind=='steps')
line = feature.centerline
width = feature.geometry.area / line.length
core = line.buffer(.35*width, cap_style='flat')
count = _stair_count(feature)
print(feature.tags, line.wkt, width, count, flush=True)
payload, _, blobs, _, _ = load_place(once(root))
tiles = list(grid.tiles())
owner, = [i for i,tile in enumerate(tiles) if tile.polygon.covers(feature.geometry)]
scale = payload['metersPerStud']
catalog = furniture_free_geometry(payload,blobs,origin,shapely.STRtree([t.polygon for t in tiles]))[owner]
print(tiles[owner].key, len(catalog['ground']), flush=True)
parents = {'ground':tile_surfaces(catalog['ground'], blobs, origin, scale), 'route':tile_surfaces(catalog['route'], blobs, origin, scale)}
for i,flight in enumerate(('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')):
    pts = extract(grid, core, flight, classes=(2,))
    np.save(Path(__file__).with_name(f'north-{i}.npy'),pts)
    route, ground = [mesh_heights(parents[k],pts[:,:2]) for k in ('route','ground')]
    station = shapely.line_locate_point(line,shapely.points(pts[:,:2]),normalized=True)
    print(i,len(pts),'route mae',np.nanmean(abs(route-pts[:,2])),'ground mae',np.nanmean(abs(ground-pts[:,2])),'walking mae', np.nanmean(abs(np.fmax(route,ground)-pts[:,2])), flush=True)
    print('step coverage',np.count_nonzero(np.bincount((station*count).astype(int), minlength=count)>=2),flush=True)
    for bin in range(0,count,5):
        sel = (station>=bin/count)&(station<(bin+5)/count)
        print(bin,np.count_nonzero(sel),np.round([np.nanmedian(c[sel]) if sel.any() else np.nan for c in [pts[:,2],route,ground]],3),flush=True)
