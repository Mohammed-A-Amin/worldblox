"""Reveal locally observed stair patches without assuming each nearby flight is straight."""
import sys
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
from worldblox.mapdata import load_map

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'ground-photo-campus-v21-verified'
FLIGHTS=('CA_AlamedaCo_3_2021','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')
OTHER_JOBS={'r00_c07','r00_c08','r02_c05','r03_c07','r03_c01'}


def local_segment(feature, middle):
    line=feature.centerline
    low,high=middle-1.45,middle+1.45
    if low<.20 or high>line.length-.20:
        return None
    d=np.linspace(low,high,23)
    q=shapely.get_coordinates(shapely.line_interpolate_point(line,d))
    start,end=q[[0,-1]]
    L=np.linalg.norm(end-start)
    axis=(end-start)/L
    orth=axis[::-1]*[-1,1]
    axes=np.array([axis,orth])
    width=feature.geometry.area/line.length
    if not .80<=width<=4.8 or L<2.87 or np.max(abs((q-start)@orth))>.045:
        return None
    uv=np.array([(0,-width/2),(L,-width/2),(L,width/2),(0,width/2)])
    polygon=shapely.Polygon(uv@axes+start)
    if feature.geometry.intersection(polygon).area<.97*polygon.area:
        return None
    return polygon,start,axes,L,width


def paired(section, clouds, native):
    polygon,start,axes,L,width=section
    ds=np.linspace(0,L,49)
    mid=np.c_[ds,np.zeros(len(ds))]@axes+start
    top=mesh_heights(native['route'],mid)
    if not np.isfinite(top).all() or np.max(abs(np.diff(top)))>.39:
        return None
    result=[]
    for cloud in clouds:
        local=(cloud[:,:2]-start)@axes.T
        keep=(local[:,0]>.18)&(local[:,0]<L-.18)&(abs(local[:,1])<width*.31)
        crop,q=cloud[keep,:3],local[keep]
        if len(crop)<6 or np.ptp(q[:,0])<.85:
            return None
        route=mesh_heights(native['route'],crop[:,:2])
        ground=mesh_heights(native['ground'],crop[:,:2])
        if not np.isfinite([route,ground]).all():
            return None
        predicted=np.maximum(route,np.maximum(ground-.85,np.minimum(ground,np.interp(q[:,0],ds,top)-.145)))
        initial=np.maximum(ground,route)
        after=np.mean(abs(predicted-crop[:,2]))
        before=np.mean(abs(initial-crop[:,2]))
        if before-after<.024 or after>before*.77:
            return None
        result.append(crop)
    return ds,top,result


def screen():
    root=BASE/'Rebuilt/geometry'
    manifest=read(root/'manifest.json')
    grid=Grid(manifest['bounds_wsen'])
    origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
    tiles=list(grid.tiles())
    idx=shapely.STRtree([t.polygon for t in tiles])
    _,scenery,frozen=load_map(grid,Path('.cache/osm'),building_passages=True)
    if frozen['responses_sha256']!=read(root/'sources.json')['map']['responses_sha256']:
        raise ValueError('The map inputs differ from the frozen V21 export')
    audit=read(BASE/'V21 Route centerline audit.json')
    flagged={r['way']:r for r in audit['routes'] if r['kind']=='steps' and r['buried_over_2cm']}
    groups=defaultdict(list)
    for f in scenery.features:
        if f.id not in flagged or f.kind!='steps' or any(
            str(f.tags.get(k,v))!=v for k,v in [('layer','0'),('level','0'),('bridge','no'),('tunnel','no')]):
            continue
        for step in np.arange(1,f.centerline.length,2.0):
            part=local_segment(f,step)
            if part is None:
                continue
            region,*_=part
            candidate=idx.query(region.buffer(.12),predicate='within')
            if len(candidate)==1 and tiles[candidate[0]].key not in OTHER_JOBS:
                groups[candidate[0]].append((f,part))
    native,_,arrays,_,_=load_place(once(BASE))
    scale=native['metersPerStud']
    catalog=furniture_free_geometry(native,arrays,origin,idx)
    sites, data, accepted, checked=[],{},set(),0
    for i,items in groups.items():
        layer=catalog[i]
        if not layer['route'] or not layer['ground'] or not any(
            r['node']==tiles[i].key+'_ground' for r in layer['ground']):
            continue
        parts={k:tile_surfaces(layer[k],arrays,origin,scale) for k in ('route','ground')}
        xy=np.asarray([start+axes[0]*L/2 for _,(_,start,axes,L,_) in items])
        depth=mesh_heights(parts['ground'],xy)-mesh_heights(parts['route'],xy)
        bank=[items[k] for k in np.argsort(depth)[::-1] if depth[k]>.055]
        if not bank:
            continue
        region=shapely.union_all([part[0] for f,part in bank if f.id not in accepted])
        if region.is_empty:
            continue
        clouds=[extract(grid,region,flight,classes=(2,)) for flight in FLIGHTS]
        occupied=[]
        for f,part in bank:
            if f.id in accepted or any(part[0].intersects(r) for r in occupied):
                continue
            checked+=1
            fit=paired(part,clouds,parts)
            if fit is None:
                continue
            _,start,axes,L,width=part
            ds,top,crops=fit
            sites.append({'way':f.id,'tile':tiles[i].key,'start':start.tolist(),'axes':axes.tolist(),
                          'tread_stations_m':ds.tolist(),'tread_heights_m':top.tolist(),'length_m':L,'width_m':width})
            data[f.id]=np.vstack([np.column_stack((np.repeat(j,len(c)),c)) for j,c in enumerate(crops)])
            occupied.append(part[0].buffer(.25))
            accepted.add(f.id)
    write_json(HERE/'screen.json',{'eligible_routes':len(flagged),'candidate_sections_tested':checked,
                                  'cases':sites,'flights':FLIGHTS})
    np.savez_compressed(HERE/'survey-probes.npz',**data)
    print('Lidar-screened local sections',checked,len(sites),flush=True)


if __name__=='__main__':
    screen()
    sys.path.insert(0,str(HERE.parent/'stair-network-v19'))
    import replay
    replay.HERE=HERE
    replay.BASE=BASE
    replay.DEST=HERE/'Berkeley - Locally Surveyed Stair Beds.rbxlx'
    replay.run()
