import json
from pathlib import Path

import laspy
import numpy as np
import shapely
from scipy.spatial import cKDTree

from audit_native_routes import sample_routes, tile_surfaces, GROUND, TILE_PREFIX
from benchmark_native import load_place, once, read
from grade_native_crossings import PAVING
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count
from worldblox.survey import _intersects, _mercator, GEODETIC_RADIUS

OUT = Path(__file__).parent
BASE = OUT.parents[1] / 'ground-photo-campus-v19-verified'
WAYS = {'w1013176573','w60787284','w60775747'}
FLIGHTS = ('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')


def survey(grid, bounds, dataset):
    raw = Path('.cache/worldblox/survey/raw') / dataset
    lon, lat = grid.lonlat(np.array(bounds[::2]), np.array(bounds[1::2]))
    x, y = _mercator(lon, lat)
    bbox = x.min(), y.min(), x.max(), y.max()
    cube = read(raw / 'ept.json')['bounds']
    paths = sorted(p for p in (raw/'ept-data').glob('*.laz') if _intersects(p.stem,bbox,cube))
    pts = []
    for path in paths:
        cloud = laspy.read(path)
        xx, yy = np.asarray(cloud.x), np.asarray(cloud.y)
        keep = (xx>=bbox[0]) & (xx<=bbox[2]) & (yy>=bbox[1]) & (yy<=bbox[3]) & ~np.asarray(cloud.withheld,dtype=bool) & (np.asarray(cloud.classification)==2)
        lon = np.degrees(xx[keep]/GEODETIC_RADIUS)
        lat = np.degrees(np.arctan(np.sinh(yy[keep]/GEODETIC_RADIUS)))
        x, z = grid.project(lon,lat)
        pts.append(np.column_stack([x,z,np.asarray(cloud.z)[keep]]))
    return np.concatenate(pts) if pts else np.empty((0,3)), len(paths)


def main():
    manifest = read(BASE/'Rebuilt/geometry/manifest.json')
    grid = Grid(manifest['bounds_wsen'])
    origin = np.array(manifest['assembled_origin_east_up_south_m'])
    _, scenery, frozen = load_map(grid, Path('.cache/osm'), building_passages=True)
    assert frozen['responses_sha256'] == read(BASE/'Rebuilt/geometry/sources.json')['map']['responses_sha256']
    routes, xy = sample_routes(scenery)
    payload, _, blobs, _, _ = load_place(once(BASE))
    scale = payload['metersPerStud']
    result = {}
    offset = 0
    for feature,count in routes:
        points = xy[offset:offset+count]
        offset += count
        if feature.id not in WAYS:
            continue
        bounds = feature.geometry.buffer(1).bounds
        heights = []
        own = []
        for mesh in payload['meshes']:
            node = mesh['node']
            if node.startswith('Collision-') or not mesh.get('walkable'):
                continue
            is_own = feature.id+'_' in node
            name = TILE_PREFIX.sub('',node)
            category = 'ground' if GROUND.fullmatch(name) else 'route' if PAVING.search(node) else None
            if not category:
                continue
            vertices = np.frombuffer(blobs[mesh['key']],'<f4',count=mesh['counts'][0]*3).reshape(-1,3)
            xz = (vertices[:,[0,2]].astype(float)+np.array(mesh['center'])[[0,2]])*scale+origin[[0,2]]
            if is_own:
                own.append(node)
            if not ((points>=xz.min(axis=0)-.001)&(points<=xz.max(axis=0)+.001)).all(axis=1).any():
                continue
            h = mesh_heights(tile_surfaces([mesh],blobs,origin,scale),points)
            if np.isfinite(h).any():
                heights.append((node,category,h))
        flights = {}
        for date in FLIGHTS:
            cloud,nodes = survey(grid,bounds,date)
            corridor = shapely.distance(shapely.points(cloud[:,:2]),feature.centerline)
            near = cloud[corridor <= .50]
            matches = cKDTree(near[:,:2]).query_ball_point(points,.50)
            flights[date] = {'cached_laz_nodes':nodes,'class_2_bbox':len(cloud),'class_2_corridor':len(near),
                             'stations':[near[ids].round(4).tolist() for ids in matches]}
        def hits(i, category):
            return sorted([(node,round(float(h[i]),5)) for node,c,h in heights if c==category and np.isfinite(h[i])],key=lambda item:-item[1])
        result[feature.id] = {'name':feature.tags.get('name'),'count':count,'procedural_step_count':_stair_count(feature),
                             'tags':feature.tags,'own_nodes':sorted(set(own)),'surveys':flights,
                             'stations':[{'xz':p.tolist(),'ground':hits(i,'ground'),'route':hits(i,'route')} for i,p in enumerate(points)]}
        print(feature.id, result[feature.id]['tags'],len(own),[(f,p['class_2_corridor']) for f,p in flights.items()],flush=True)
        for i,row in enumerate(result[feature.id]['stations']):
            print(i,row['ground'][:1],row['route'][:3],[(len(p['stations'][i]), round(np.median(np.array(p['stations'][i])[:,2]),3) if p['stations'][i] else None) for p in flights.values()],flush=True)
    (OUT/'packed-survey-probe.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
