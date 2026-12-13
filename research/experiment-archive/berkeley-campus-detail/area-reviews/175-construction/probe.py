from pathlib import Path
import hashlib
import numpy as np
import shapely
from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import load_place, once, read
from returns_fit import extract
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count

root = Path(__file__).resolve().parents[2] / 'ground-photo-campus-v19-verified'
geometry = root / 'Rebuilt/geometry'
manifest = read(geometry / 'manifest.json')
origin = np.array(manifest['assembled_origin_east_up_south_m'])
grid = Grid(manifest['bounds_wsen'])
_, scenery, frozen = load_map(grid, Path('.cache/osm'), building_passages=True)
assert frozen['responses_sha256'] == read(geometry / 'sources.json')['map']['responses_sha256']
with once(root).open('rb') as f:
    assert hashlib.file_digest(f, 'sha256').hexdigest() == 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
payload, _, blobs, _, _ = load_place(once(root))
tiles = list(grid.tiles())
index = shapely.STRtree([t.polygon for t in tiles])
catalog = furniture_free_geometry(payload, blobs, origin, index)
for f in scenery.features:
    if f.id not in ('w1033362960','w38939370') or f.kind != 'steps':
        continue
    line = f.centerline
    width = f.geometry.area / line.length
    ids = index.query(f.geometry, predicate='intersects')
    print(f.id,f.tags,line.wkt,width,_stair_count(f),[tiles[i].key for i in ids],flush=True)
    bodies = {}
    for category in ('ground','route'):
        rows = {row['key']: row for i in ids for row in catalog[i][category]}
        for row in rows.values():
            body = tile_surfaces([row], blobs, origin, payload['metersPerStud'])
            minimum, maximum = body.bounds[:, [0,2]]
            if f.geometry.intersects(shapely.box(*minimum,*maximum)):
                bodies.setdefault(category,[]).append((row,body))
    def levels(xy, detail=False):
        result, columns = {}, {}
        for category, parts in bodies.items():
            ys = np.array([mesh_heights(body,xy) for _,body in parts])
            columns[category] = ys
            result[category] = np.fmax.reduce(ys,axis=0)
        if detail:
            for j,(ground,route) in enumerate(zip(result['ground'],result['route'])):
                def top(k,y):
                    return [r['node'] for (r,_),z in zip(bodies[k],columns[k][:,j]) if abs(y-z)<1e-7]
                print(j, round(ground-route,3),top('ground',ground),top('route',route),flush=True)
        return result['ground'],result['route']
    stations = np.arange(1,line.length,2)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line,stations))
    levels(xy,True)
    for year,flight in [(2021,'CA_AlamedaCo_3_2021'),(2018,'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
        pts = extract(grid,line.buffer(.35*width,cap_style='flat'),flight,classes=(2,))
        ground,route=levels(pts[:,:2])
        station = shapely.line_locate_point(line,shapely.points(pts[:,:2]))
        arr = np.c_[station,pts[:,:3],ground,route]
        np.save(Path(__file__).parent / f'{f.id}-{year}.npy',arr)
        print(year,len(pts),flush=True)
        for lo in np.arange(0,line.length,2):
            a = arr[(arr[:,0]>=lo)&(arr[:,0]<lo+2)]
            if len(a):
                obs,g,r = a[:,3:].T
                buried = g>r+.02
                print(int(lo),len(a),int(buried.sum()),np.round(np.nanmedian(a[:,3:],axis=0),2),np.round([np.nanmean(abs(g-obs)),np.nanmean(abs(r-obs)),np.nanmean(abs(np.fmax(g,r)-obs))],3),flush=True)
