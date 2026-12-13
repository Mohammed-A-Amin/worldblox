from pathlib import Path
import json
import numpy as np
import shapely
from audit_native_routes import furniture_free_geometry, tile_surfaces, sample_routes
from benchmark_native import load_place, once, read
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count
from returns_fit import extract

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1] / 'ground-photo-campus-v19-verified'
MANIFEST = read(BASE / 'Rebuilt/geometry/manifest.json')
ORIGIN = np.asarray(MANIFEST['assembled_origin_east_up_south_m'])
GRID = Grid(MANIFEST['bounds_wsen'])
TILES = list(GRID.tiles())
OWNER = next(i for i,t in enumerate(TILES) if t.key=='r01_c05')
INDEX = shapely.STRtree([t.polygon for t in TILES])
WAYS = {'w24054423','w262146498','w262173804'}
SOURCE = once(BASE)
assert checksum(SOURCE)=='b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
_, scenery, frozen = load_map(GRID,Path('.cache/osm'),building_passages=True)
assert frozen['responses_sha256']==read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
payload, _, blobs, _, _ = load_place(SOURCE)
layer = furniture_free_geometry(payload,blobs,ORIGIN,INDEX)[OWNER]
def build(rows):
    return tile_surfaces(rows,blobs,ORIGIN,payload['metersPerStud'])
ground = build(layer['ground'])
route = build(layer['route'])
routes, xy = sample_routes(scenery)
position = 0
for way, count in routes:
    q = xy[position:position+count]
    position += count
    if way.id not in WAYS or way.kind != 'steps':
        continue
    print(way.id,way.tags,way.centerline.wkt,way.geometry.area/way.centerline.length,_stair_count(way),flush=True)
    print('owner',TILES[OWNER].polygon.covers(way.geometry),flush=True)
    ge,ro = [mesh_heights(m,q) for m in (ground,route)]
    print('station x z ground route delta',np.c_[np.arange(1,2*count,2),q,ge,ro,ge-ro].round(3),flush=True)
    for row in layer['route']:
        pos = np.frombuffer(blobs[row['key']],'<f4',count=row['counts'][0]*3).reshape(-1,3)
        pos = (pos + row['center'])*payload['metersPerStud']+ORIGIN
        lo,hi = pos[:,[0,2]].min(0),pos[:,[0,2]].max(0)
        if not (((q>=lo)&(q<=hi)).all(axis=1)).any():
            continue
        h = mesh_heights(build([row]),q)
        if np.isfinite(h).any():
            print(row['node'],row['key'],h.round(3),flush=True)
    core=way.centerline.buffer(.35*way.geometry.area/way.centerline.length,cap_style='flat')
    for year, flight in [(2021,'CA_AlamedaCo_3_2021'),(2018,'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
        pts=extract(GRID,core,flight,classes=(2,))
        np.save(OUT/f'{way.id}-{year}.npy',pts)
        print('survey',year,len(pts),flush=True)
        if len(pts):
            g,r=[mesh_heights(m,pts[:,:2]) for m in (ground,route)]
            station=shapely.line_locate_point(way.centerline,shapely.points(pts[:,:2]))
            for center in np.arange(1,2*count,2):
                subset=abs(station-center)<1
                levels=[pts[:,2],g,r,np.fmax(g,r)]
                print(center,int(subset.sum()),[round(float(np.nanmedian(h[subset])),3) if subset.any() else None for h in levels],flush=True)
            print('MAE ground route visible', [float(np.nanmean(abs(h-pts[:,2]))) for h in (g,r,np.fmax(g,r))],flush=True)
