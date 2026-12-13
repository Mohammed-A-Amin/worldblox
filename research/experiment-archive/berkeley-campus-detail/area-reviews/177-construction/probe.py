from pathlib import Path
import numpy as np
import shapely
from audit_native_routes import furniture_free_geometry, tile_surfaces, sample_routes
from benchmark_native import load_place, once, read
from returns_fit import extract
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1] / 'ground-photo-campus-v19-verified'
WAYS = ('w184900408','w128463535','w1316040017')
FLIGHTS = ('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')
manifest = read(BASE/'Rebuilt/geometry/manifest.json')
origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
grid = Grid(manifest['bounds_wsen'])
_, scenery, frozen = load_map(grid, Path('.cache/osm'), building_passages=True)
assert frozen['responses_sha256'] == read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
tiles = list(grid.tiles())
owner = next(i for i,t in enumerate(tiles) if t.key=='r01_c04')
payload, _, blobs, _, _ = load_place(once(BASE))
scale = payload['metersPerStud']
catalog = furniture_free_geometry(payload,blobs,origin,shapely.STRtree([t.polygon for t in tiles]))[owner]
route_samples, points = sample_routes(scenery)
groups = {}
offset = 0
for feature,count in route_samples:
    samples = points[offset:offset+count]
    offset += count
    if feature.id in WAYS:
        groups[feature.id] = feature, samples

def surface(rows):
    return tile_surfaces(rows,blobs,origin,scale)

def heights(mesh, coords):
    return mesh_heights(mesh,coords) if mesh is not None else np.full(len(coords),np.nan)

ground = surface(catalog['ground'])
paving = surface(catalog['route'])
for way in WAYS:
    feature, samples = groups[way]
    line = feature.centerline
    width = feature.geometry.area/line.length
    print(way, line.wkt, width, _stair_count(feature), feature.tags, flush=True)
    print('audit [east south ground top_paving]', np.round(np.column_stack(
        [samples, heights(ground,samples), heights(paving,samples)]),3),flush=True)
    core = line.buffer(.35*width, cap_style='flat')
    for row in catalog['route']:
        if any(np.isfinite(heights(surface([row]),samples))):
            print('hitting chunk',row['node'],row['key'],np.round(heights(surface([row]),samples),3),flush=True)
    for flight in FLIGHTS:
        pts=extract(grid,core,flight,classes=(2,))
        g,s = [heights(k,pts[:,:2]) for k in (ground,paving)]
        keep = np.isfinite(g)&np.isfinite(s)
        print(flight,len(pts),'matched',keep.sum(), 'buried',((g>s+.02)&keep).sum(),flush=True)
        current=np.fmax(s,g)
        for name, vals in [('earth',g),('current',current),('reveal',s)]:
            delta=(vals-pts[:,2])[keep]
            print(name,'mean/median abs/bias',np.round([np.mean(abs(delta)),np.median(abs(delta)),np.median(delta)],4),flush=True)
        stations=shapely.line_locate_point(line,shapely.points(pts[:,:2]),normalized=True)
        for lo,hi in zip(np.arange(5)/5,np.arange(1,6)/5):
            ok=keep&(stations>=lo)&(stations<hi)
            if ok.any():
                print(lo,ok.sum(),np.round([np.median((a-pts[:,2])[ok]) for a in (current,s,g)],4),flush=True)
