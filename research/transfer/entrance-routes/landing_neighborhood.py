"""Measure changes around the flight against independent ground-classified returns."""
import json
import sys
from pathlib import Path
import numpy as np
import shapely
import trimesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox import mapdata
from returns_fit import extract

folders=list(map(Path,sys.argv[1:]))
meta=json.loads((folders[0]/'manifest.json').read_bytes())
g=Grid(meta['bounds_wsen'])
buildings,sc,_=mapdata.load_map(g,Path('.cache/osm'))
f=next(f for f in sc.features if f.kind=='steps' and f.id=='w407995244')
area=f.geometry.buffer(10).difference(f.geometry)
pts=extract(g,area,'USGS_LPC_CA_NoCAL_Wildfires_B5b_2018',classes=(2,))
# Equal-weight occupied cells keep dense overlapping flight lines from dominating.
cell,inverse=np.unique(np.floor(pts[:,:2]),axis=0,return_inverse=True)
points=np.array([np.median(pts[inverse==i,:3],axis=0) for i in range(len(cell))])
report={}
for folder in folders:
    scene=trimesh.load(folder/'campus.glb',process=False)
    h=np.full(len(points),np.nan)
    for name in scene.graph.nodes_geometry:
        if not (name.endswith('_ground') or any('_'+key+'_' in name for key in ('grass','brick','pavers','concrete','asphalt','gravel','stone'))):continue
        tr,key=scene.graph[name];m=scene.geometry[key].copy();m.apply_transform(tr);m.apply_translation(meta['assembled_origin_east_up_south_m'])
        lo,hi=m.bounds[:,[0,2]]
        test=((points[:,:2]>=lo)&(points[:,:2]<=hi)).all(axis=1)
        if test.any():h[test]=np.fmax(h[test],mesh_heights(m,points[test,:2]))
    err=abs(h-points[:,2]);valid=np.isfinite(err)
    report[folder.name]=dict(pairs=int(valid.sum()),mae_m=float(err[valid].mean()),p90_m=float(np.quantile(err[valid],.9)))
    for end in (0,-1):
        close=valid & (np.linalg.norm(points[:,:2]-np.array(f.centerline.coords[end]),axis=1)<=3)
        report[folder.name]['upper' if end==0 else 'lower']=dict(pairs=int(close.sum()),mae_m=float(err[close].mean()) if close.any() else None)
report['ground_posts']={}
for tile in g.tiles():
    before,after=[np.load(folder/'terrain'/(tile.key+'.npy')) for folder in folders]
    shift=after-before
    if np.max(abs(shift))<.001:continue
    w,n,e,s=tile.bounds
    x,z=np.meshgrid(np.linspace(w,e,shift.shape[1]),np.linspace(n,s,shift.shape[0]))
    affected=abs(shift)>.001
    inside=shapely.intersects_xy(shapely.union_all([p for _,p,_ in buildings]),x[affected],z[affected])
    report['ground_posts'][tile.key]=dict(changed=int(affected.sum()),inside_buildings=int(inside.sum()),max_change_m=float(np.max(abs(shift))))
Path(__file__).with_name('trim-neighborhood.json' if '-trim-' in folders[-1].name else 'endfit-neighborhood.json' if '-endfit-' in folders[-1].name else 'landing-neighborhood.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
