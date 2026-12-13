"""Find narrow terrain corrections justified by two existing lidar campaigns."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely

from audit_native_routes import furniture_free_geometry, tile_surfaces
from benchmark_native import load_place, once, read
from returns_fit import extract
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map, _stair_count

HERE = Path(__file__).parent.resolve()
BASE = HERE.parents[1] / 'ground-photo-campus-v19-verified'
DELEGATED = set('r01_c07 r02_c09 r00_c08 r01_c08 r04_c09 r01_c04 r01_c05 r04_c10 r03_c07 r03_c09 r02_c08 r00_c05 r01_c06'.split())
FLIGHTS = ('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')


def owner(feature, tiles):
    line = feature.centerline
    span = line.length
    axis = np.asarray(line.coords[-1])-line.coords[0]
    if len(line.coords)!=2 or not 1.5 <= span <= 32 or abs(np.linalg.norm(axis)-span) > .005:
        return None
    grade = feature.tags
    if any(str(grade.get(k, default))!=default for k, default in
           (('level','0'),('layer','0'),('tunnel','no'),('bridge','no'))):
        return None
    width = feature.geometry.area / span
    if not .85 <= width <= 5:
        return None
    return next((i for i,t in enumerate(tiles) if t.polygon.buffer(-.12).covers(feature.geometry)),None)


def error(heights, observed):
    return float(np.mean(abs(heights-observed)))


def project(frame, points):
    return (points-frame['start']) @ frame['axes'].T


def measure_fit(feature, donor, crops):
    line = feature.centerline
    length = line.length
    width = feature.geometry.area/length
    start,end = np.asarray(line.coords)
    axis = (end-start)/length
    axes = np.array([axis,axis[::-1]*[-1,1]])
    count = _stair_count(feature)
    mid = (np.arange(count)+.5)*length/count
    centers = np.c_[mid,np.zeros(count)]@axes+start
    nominal = mesh_heights(donor['route'],centers)
    if not np.isfinite(nominal).all() or np.max(abs(np.diff(nominal)))>.36:
        return None
    samples={}
    measured=[]
    for dataset, cloud in zip(FLIGHTS, crops, strict=True):
        loc = (cloud[:,:2]-start)@axes.T
        keep = ((loc[:,0]>.15)&(loc[:,0]<length-.15)&(abs(loc[:,1])<width*.30))
        pts,loc = cloud[keep,:3],loc[keep]
        if len(pts) < 12 or np.count_nonzero(np.bincount((loc[:,0]*8/length).astype(int),minlength=8)) < 5:
            return None
        earth = mesh_heights(donor['ground'],pts[:,:2])
        tread = mesh_heights(donor['route'],pts[:,:2])
        if not (np.isfinite(earth).all() and np.isfinite(tread).all()):
            return None
        before=error(np.maximum(earth,tread),pts[:,2])
        changed_top=np.minimum(earth,np.interp(loc[:,0],mid,nominal)-.14)
        after=error(np.maximum.reduce((earth-.85,changed_top,tread)), pts[:,2])
        if before-after<.010 or after > before*.92:
            return None
        samples[dataset]={'returns':len(pts),'baseline_mae_m':before,'idealized_mae_m':after}
        measured.append(pts)
    return {'way':feature.id,'start':start.tolist(),'axes':axes.tolist(),'width_m':width,
            'length_m':length,'tread_stations_m':mid.tolist(),'tread_heights_m':nominal.tolist(),
            'flight_screen':samples},measured


def screen():
    geom = BASE/'Rebuilt/geometry'
    meta = read(geom/'manifest.json')
    grid = Grid(meta['bounds_wsen'])
    tiles=list(grid.tiles())
    index=shapely.STRtree([k.polygon for k in tiles])
    origin = np.asarray(meta['assembled_origin_east_up_south_m'])
    routes={r['way']:r for r in read(BASE/'V19 Route centerline audit.json')['routes']
            if r['buried_over_2cm']>=2 and r['highway']=='steps'}
    _,scenery,frozen=load_map(grid,Path('.cache/osm'),building_passages=True)
    assert frozen['responses_sha256'] == read(geom/'sources.json')['map']['responses_sha256']
    grouped = defaultdict(list)
    for f in scenery.features:
        if f.id not in routes or f.kind!='steps':
            continue
        i=owner(f,tiles)
        if i is not None and tiles[i].key not in DELEGATED:
            grouped[i].append(f)
    payload,_,blobs,_,_=load_place(once(BASE))
    scale=payload['metersPerStud']
    catalog=furniture_free_geometry(payload,blobs,origin,index)
    cases, cache = [], {}
    screened=0
    for i,fs in sorted(grouped.items()):
        donor = {k:tile_surfaces(catalog[i][k],blobs,origin,scale) for k in ('route','ground')}
        if any(v is None for v in donor.values()):
            continue
        region=shapely.union_all([f.geometry for f in fs])
        crops=[extract(grid,region,flight,classes=(2,)) for flight in FLIGHTS]
        for f in fs:
            screened+=1
            candidate=measure_fit(f,donor,crops)
            if not candidate:
                continue
            rec, clouds=candidate
            rec['tile']=tiles[i].key
            rec['route_centerline_before']=routes[f.id]
            cases.append(rec)
            cache[f.id]=np.vstack([np.column_stack((np.repeat(j,len(c)),c)) for j,c in enumerate(clouds)])
            print(f.id,tiles[i].key,rec['flight_screen'],flush=True)
    np.savez_compressed(HERE/'survey-probes.npz',**cache)
    write_json(HERE/'screen.json',{'eligible_routes':screened,'cases':cases,'flights':FLIGHTS,
                                   'excluded_tiles':sorted(DELEGATED)})
    print('Eligible and admitted',screened,len(cases),flush=True)


if __name__=='__main__':
    screen()
