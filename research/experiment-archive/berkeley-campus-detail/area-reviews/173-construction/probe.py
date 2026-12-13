from pathlib import Path

import numpy as np
import shapely

from audit_native_routes import furniture_free_geometry, sample_routes, tile_surfaces
from benchmark_native import load_place, once, read
from returns_fit import extract
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count

ROOT = Path(__file__).parent
BASE = ROOT.parents[1] / 'ground-photo-campus-v19-verified'
WAYS = {'w311059231', 'w311059232', 'w1013176532', 'w1013176571'}
FLIGHTS = ('CA_AlamedaCo_3_2021', 'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')


def summarize(points, levels):
    ground, route = levels['ground'], levels['route']
    buried = ground > route + .02
    visible = np.fmax(ground, route)
    return {
        'matched': len(points),
        'buried': int(buried.sum()),
        'whole_existing_mae_m': float(np.mean(abs(visible-points[:,2]))),
        'whole_exposed_mae_m': float(np.mean(abs(route-points[:,2]))),
        'buried_existing_mae_m': float(np.mean(abs(visible[buried]-points[buried,2]))) if buried.any() else None,
        'buried_exposed_mae_m': float(np.mean(abs(route[buried]-points[buried,2]))) if buried.any() else None,
    }


def main():
    manifest = read(BASE/'Rebuilt/geometry/manifest.json')
    origin = np.asarray(manifest['assembled_origin_east_up_south_m'])
    grid = Grid(manifest['bounds_wsen'])
    scenery = load_map(grid, Path('.cache/osm'), building_passages=True)[1]
    routes, centerlines = sample_routes(scenery)
    payload, _, blobs, _, _ = load_place(once(BASE))
    tiles = list(grid.tiles())
    index = shapely.STRtree([t.polygon for t in tiles])
    owner = next(i for i,t in enumerate(tiles) if t.key == 'r02_c09')
    catalog = furniture_free_geometry(payload, blobs, origin, index)[owner]
    scale = payload['metersPerStud']
    bodies = {k:tile_surfaces(rows, blobs, origin, scale) for k,rows in catalog.items()}
    meshes = {k:[(r['node'],tile_surfaces([r],blobs,origin,scale)) for r in rows] for k,rows in catalog.items()}
    observations = {}
    offset = 0
    for f,count in routes:
        xy = centerlines[offset:offset+count]
        offset += count
        if f.id not in WAYS:
            continue
        line = f.centerline
        width = f.geometry.area/line.length
        core = line.buffer(width*.35, cap_style='flat')
        heights = {k:mesh_heights(body,xy) for k,body in bodies.items()}
        buried = heights['ground']>heights['route']+.02
        contributing = {}
        for role, rows in meshes.items():
            for node, mesh in rows:
                vals = mesh_heights(mesh,xy)
                if np.isfinite(vals).any():
                    contributing.setdefault(role,{})[node] = np.where(np.isfinite(vals),vals,None).tolist()
        matches = []
        nearby = [(a.id,a.kind,round(float(a.geometry.intersection(core).area),3))
                  for a in scenery.features if a.id!=f.id and a.kind in ('steps','road','bridge')
                  and a.geometry.intersection(core).area > 1e-5]
        for flight in FLIGHTS:
            pts = extract(grid,core,flight,classes=(2,))
            np.save(ROOT/f'{f.id}-{flight}.npy', pts)
            levels = {k:mesh_heights(body,pts[:,:2]) for k,body in bodies.items()}
            valid = np.isfinite(levels['ground']) & np.isfinite(levels['route'])
            matches.append({'flight':flight,'observed':len(pts),**summarize(pts[valid],{k: v[valid] for k,v in levels.items()})})
        observations[f.id] = {
            'existing_estimated_step_count':_stair_count(f), 'width_m':width,
            'geometry_in_owner_tile':bool(tiles[owner].polygon.covers(f.geometry)),
            'centerline_coordinates':list(line.coords), 'positions':count,
            'buried':int(buried.sum()), 'buried_sample_indices_zero_based':np.flatnonzero(buried).tolist(),
            'ground_minus_route_m':(heights['ground']-heights['route']).tolist(),
            'contributors_by_sample':contributing,'overlapping_mapped_route_core_m2':nearby,'surveys':matches,
        }
        print(f.id, count, int(buried.sum()), matches, flush=True)
        write_json(ROOT/'observations.json',observations)


if __name__ == '__main__':
    main()
