from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely

from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import load_place, once, read
from returns_fit import extract
from treads import separate_treads
from surveyed_crossings import checksum
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count

OUT = Path(__file__).parent.resolve()
BASE = OUT.parents[1] / 'ground-photo-campus-v19-verified'
TILE = 'r02_c08'
WAY = 'w32224819'
EXPECTED = 'b5cd0d05a53ec8d87d00660c967c204d0cf70e763f5757de09008e69d5a33288'
FLIGHTS = {'2021': 'CA_AlamedaCo_3_2021', '2018': 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018'}

def setup():
    manifest = read(BASE/'Rebuilt/geometry/manifest.json')
    grid = Grid(manifest['bounds_wsen'])
    _, scenery, frozen = load_map(grid, Path('.cache/osm'), building_passages=True)
    assert frozen['responses_sha256'] == read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
    feature = next(f for f in scenery.features if f.id == WAY and f.kind == 'steps')
    tiles = list(grid.tiles())
    index = shapely.STRtree([tile.polygon for tile in tiles])
    owner = next(i for i, tile in enumerate(tiles) if tile.key == TILE)
    return manifest, grid, scenery, feature, index, owner

def meshes(packed, origin, index, owner):
    payload, _, blobs, _, _ = packed
    scale = payload['metersPerStud']
    catalog = furniture_free_geometry(payload, blobs, origin, index)[owner]
    groups = defaultdict(list)
    for row in catalog['route']:
        name = row['node']
        groups['stair' if f'_{WAY}_' in name else 'overlapping_route'].append(row)
    groups['ground'] = catalog['ground']
    return groups, {name: tile_surfaces(rows, blobs, origin, scale) for name, rows in groups.items()}

def heights(layers, xy):
    out = {name: mesh_heights(mesh, xy) for name, mesh in layers.items()}
    out['highest_route'] = np.fmax(out.get('stair', np.full(len(xy), np.nan)), out['overlapping_route'])
    out['walking_top'] = np.fmax(out['highest_route'], out['ground'])
    return out

def safe_list(values):
    return [round(float(n), 5) if np.isfinite(n) else None for n in values]

def main():
    manifest, grid, scenery, feature, index, owner = setup()
    source = once(BASE)
    assert checksum(source) == EXPECTED
    line = feature.centerline
    width = feature.geometry.area / line.length
    print(line.wkt, feature.tags, width, _stair_count(feature), flush=True)
    print('owner fraction', feature.geometry.intersection(index.geometries[owner]).area/feature.geometry.area, flush=True)
    packed = load_place(source)
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    groups,layers = meshes(packed,origin,index,owner)
    replacement, identities = separate_treads(groups,packed,origin,feature)
    layers.update(replacement)
    write_json(OUT/'tread-faces.json',{'matched_top_faces':identities})
    station = np.arange(1,line.length,2.)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line,station))
    h = heights(layers,xy)
    print('nodes', {name: sorted({r['node'] for r in rows if name!='overlapping_route'}) for name,rows in groups.items()},flush=True)
    print(np.column_stack([station,*h.values()]).round(3),flush=True)
    core = line.buffer(.35*width,cap_style='flat')
    stats = {}
    for year,dataset in FLIGHTS.items():
        pts = extract(grid,core,dataset,classes=(2,))
        np.save(OUT/f'ground-{year}.npy',pts)
        levels = heights(layers,pts[:,:2])
        p_station=shapely.line_locate_point(line,shapely.points(pts[:,:2]))
        metrics = {name: {'hits':int(np.isfinite(y).sum()), 'mae_m':float(np.nanmean(abs(y-pts[:,2]))) if np.isfinite(y).any() else None} for name,y in levels.items()}
        bins = []
        for s in np.arange(0,line.length,2):
            use=(p_station>=s)&(p_station<s+2)
            bins.append({'station_start_m':float(s),'returns':int(use.sum()),'median_m':safe_list([np.nanmedian(v[use]) if np.isfinite(v[use]).any() else np.nan for v in [pts[:,2],*levels.values()]])})
        stats[year]={'dataset':dataset,'returns':len(pts),'metrics':metrics,'bins':bins}
        print(year,len(pts),metrics,flush=True)
        print([(b['station_start_m'],b['returns'],b['median_m']) for b in bins],flush=True)
    write_json(OUT/'matched-probe.json',{'sha256':EXPECTED,'tile':TILE,'way':WAY,'mapped_tags':feature.tags,'step_count':_stair_count(feature),'coordinates':list(line.coords),'width_m':width,'owner_area_fraction':feature.geometry.intersection(index.geometries[owner]).area/feature.geometry.area,'station_m':safe_list(station),'height_m':{name:safe_list(y) for name,y in h.items()},'ground_and_tread_nodes':{name:sorted({r['node'] for r in groups.get(name,[])}) for name in ('ground','stair')},'buried_over_2cm':int((h['ground']>h['highest_route']+.02).sum()),'survey_bin_columns':['survey',*h.keys()],'survey':stats})

if __name__ == '__main__':
    main()
