"""Fit candidate stair breaks from primary returns on all other tagged directed flights."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shapely
from returns_fit import extract
from worldblox import mapdata
from worldblox.grid import Grid
from worldblox.terrain import TerrainFaces

control=next(Path('build').glob('*preserve-trim-endfit-shortflight-risk'))
grid=Grid(json.loads((control/'manifest.json').read_bytes())['bounds_wsen'])
cache=Path('.cache/flight-transfer')
tiles=[(t,TerrainFaces(t.bounds,np.load(control/'terrain'/(t.key+'.npy')))) for t in grid.tiles()]

def work(f):
    line=f.centerline; length=line.length; count=mapdata._stair_count(f)
    sign=1 if f.tags['incline']=='up' else -1
    row=dict(count=count,length_m=length,incline=f.tags['incline'])
    for role,dataset in [('primary','CA_AlamedaCo_3_2021'),('reference','USGS_LPC_CA_NoCAL_Wildfires_B5b_2018')]:
        pts=extract(grid,f.geometry,dataset,classes=(0,1,2,8))
        xy=pts[:,:2]
        dist=shapely.distance(line,shapely.points(xy))
        h=np.full(len(pts),np.nan)
        for tile,terrain in tiles:
            w,n,e,s=tile.bounds
            test=(xy[:,0]>=w)&(xy[:,0]<=e)&(xy[:,1]>=n)&(xy[:,1]<=s)
            if test.any():h[test]=terrain.height(xy[test])
        keep=(pts[:,3]==pts[:,4]) & (dist<.3*f.geometry.area/length) & (abs(pts[:,2]-h)<1.)
        arr=pts[keep,:3];np.save(cache/f'{f.id}-{role}.npy',arr)
        row[role+'_returns']=len(arr)
        if role=='primary':
            at=shapely.line_locate_point(line,shapely.points(arr[:,:2]))
            idx=np.floor(at/.10).astype(int)
            unique=np.unique(idx)
            station=np.array([np.median(at[idx==j]) for j in unique])
            top=np.array([np.median(arr[idx==j,2]) for j in unique])
    if len(top)<max(12,3*count) or station[0]>.35 or length-station[-1]>.35:
        return f.id,row
    best=None
    for run in np.arange(.20,min(.61,length/count)+.001,.025):
        starts=np.arange(.05,length-(count-1)*run-.05,.05)
        if not len(starts):continue
        levels=np.clip(np.floor((station-starts[:,None])/run)+1,0,count)
        centered=levels-levels.mean(axis=1)[:,None]
        rise=centered@(top-top.mean())/np.maximum((centered**2).sum(axis=1),1e-8)
        upper=top.mean()-rise*levels.mean(axis=1)
        err=np.abs(top-upper[:,None]-rise[:,None]*levels).mean(axis=1)
        err[(rise*sign<.08)|(rise*sign>.24)|(levels.min(axis=1)>0)|(levels.max(axis=1)<count)]=np.inf
        i=np.argmin(err)
        if np.isfinite(err[i]) and (best is None or err[i]<best[0]):
            best=(err[i],starts[i],run,upper[i],rise[i])
    if best:
        loss,start,run,height,rise=best
        row['fit_mae_m']=loss
        if loss<=.06:
            row['profile']=dict(first_drop_m=start,tread_run_m=run,upper_landing_height_m=height,rise_m=rise)
    return f.id,row

if __name__=='__main__':
    _,scene,_=mapdata.load_map(grid,Path('.cache/osm'))
    features=[f for f in scene.features if f.kind=='steps' and f.id!='w407995244'
              and grid.polygon.covers(f.geometry) and f.tags.get('step_count','').isdecimal()
              and 2<=int(f.tags['step_count'])<=160 and f.tags.get('incline') in ('up','down')]
    cache.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool: rows=dict(pool.map(work,features))
    Path(__file__).with_name('batch-profiles.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(len(rows),sum('profile' in r for r in rows.values()),flush=True)
