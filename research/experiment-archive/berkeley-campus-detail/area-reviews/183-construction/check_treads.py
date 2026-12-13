import json
import numpy as np
import shapely
from probe import OUT, BASE, WAYS, FLIGHTS
from benchmark_native import geometry_columns, once, load_place, read
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from audit_native_routes import furniture_free_geometry, tile_surfaces

packed=load_place(once(BASE))
payload,_,blobs,_,_=packed
manifest=read(BASE/'Rebuilt/geometry/manifest.json')
origin=np.asarray(manifest['assembled_origin_east_up_south_m'])
scale=payload['metersPerStud']
grid=Grid(manifest['bounds_wsen'])
tiles=list(grid.tiles())
idx=next(i for i,t in enumerate(tiles) if t.key=='r00_c05')
per_tile=furniture_free_geometry(payload,blobs,origin,shapely.STRtree([t.polygon for t in tiles]))[idx]
ground=tile_surfaces(per_tile['ground'],blobs,origin,scale)
other=tile_surfaces([r for r in per_tile['route'] if r['key']!='mesh_01268'],blobs,origin,scale)
row=next(r for r in per_tile['route'] if r['key']=='mesh_01268')
tri=(geometry_columns(row,blobs[row['key']])[0].astype(float)+row['center'])*scale+origin
observations=json.loads((OUT/'observations.json').read_text())
report={}
for way in WAYS:
    obs=observations[way]
    line=shapely.from_wkt(obs['centerline_wkt'])
    start,end=np.asarray(line.coords)
    axis=(end-start)/line.length
    across=axis[::-1]*[-1,1]
    local=tri[:,:,[0,2]]-start
    x=local@axis
    z=local@across
    step=obs['source_count']
    pitch=line.length/step
    stations=np.rint(x/pitch).astype(int)
    flat=(np.ptp(tri[:,:,1],axis=1)<1e-5)
    aligned=np.max(abs(x-stations*pitch),axis=1)<2e-4
    edge=np.max(abs(abs(z)-obs['width_m']/2),axis=1)<2e-4
    tread=flat & aligned & edge & (stations.min(axis=1)>=0) & (stations.max(axis=1)<=step) & (np.ptp(stations,axis=1)==1)
    import trimesh
    def body(mask):
        vertices=tri[mask].reshape(-1,3)
        return trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),process=False)
    steps=body(tread)
    rest=body(~tread)
    def yvals(xy):
        return mesh_heights(ground,xy),mesh_heights(steps,xy),np.fmax(mesh_heights(rest,xy),mesh_heights(other,xy))
    center=np.asarray(obs['centerline'],dtype=float)
    g,t,a=yvals(center[:,1:3])
    output={'packed_tread_top_faces':int(tread.sum()),'packed_tread_intervals':int(len(np.unique(stations[tread].min(axis=1)))),
            'centerline':[], 'matched':{}}
    for d,earth,tread_top,overlap in zip(center[:,0],g,t,a):
        output['centerline'].append({'station_m':d,'terrain':earth,'tread':tread_top,'overlapping_route':overlap,
                                    'buried':bool(earth>np.fmax(tread_top,overlap)+.02)})
    for flight in FLIGHTS:
        pts=np.load(OUT/f'{way}-{flight}.npy')
        g,t,a=yvals(pts[:,:2])
        route=np.fmax(t,a)
        affected=(g>route+.02) & np.isfinite(t) & (~np.isfinite(a) | (a<=t+.02))
        info={'all_count':len(pts),'affected_count':int(affected.sum()),'tread_hits':int(np.isfinite(t).sum()),'higher_overlap_hits':int((a>t+.02).sum())}
        if affected.any():
            error_before=g[affected]-pts[affected,2]
            error_trial=route[affected]-pts[affected,2]
            info.update(stations_m=(np.round((pts[affected,:2]-start)@axis,3)).tolist(),
                        v19_mean_abs_error_m=np.mean(abs(error_before)).item(),
                        exposed_tread_trial_mean_abs_error_m=np.mean(abs(error_trial)).item(),
                        v19_median_bias_m=np.median(error_before).item(),
                        exposed_tread_trial_median_bias_m=np.median(error_trial).item())
        output['matched'][flight]=info
    report[way]=output
def clean(value):
    if isinstance(value,float) and not np.isfinite(value):
        return None
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    return value
(OUT/'packed-readback.json').write_text(json.dumps(clean(report),allow_nan=False,indent=2)+'\n')
print(json.dumps(clean(report),allow_nan=False,indent=2))
