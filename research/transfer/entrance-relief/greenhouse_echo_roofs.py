"""Fit repeated roof ridges to upper first returns and grade on an independent flight."""
import json
from pathlib import Path

import numpy as np
import shapely
import trimesh
from scipy.optimize import least_squares
from scipy.stats import binned_statistic_2d
from part_roof_heights import FLIGHTS, Grid, extract, load_map
from worldblox.experiment import mesh_heights


def cells(points):
    first=points[points[:,3]==1]
    step=.5
    bounds=[np.arange(np.floor(a.min())-step,np.ceil(a.max())+1,step) for a in first[:,:2].T]
    raster=binned_statistic_2d(*first[:,:2].T,first[:,2],statistic='median',bins=bounds).statistic
    i,j=np.nonzero(np.isfinite(raster))
    return np.column_stack([bounds[0][i]+step/2,bounds[1][j]+step/2,raster[i,j]])


def fit(samples, rect):
    corner=np.asarray(rect.exterior.coords)[:4]
    edges=np.roll(corner,-1,axis=0)-corner
    models=[]
    for edge in edges[:2]:
        axis=edge/np.linalg.norm(edge)
        projected=(corner-corner[0])@axis
        span=np.ptp(projected)
        t=((samples[:,:2]-corner[0])@axis-projected.min())/span
        for count in range(1,min(20,int(span/2))+1):
            def predict(param):
                base,amp,phase=param
                return base+amp*(1-abs(2*((t*count+phase)%1)-1))
            mid=np.median(samples[:,2])
            for phase in [0,.5]:
                sol=least_squares(lambda p:predict(p)-samples[:,2],[mid,1.,phase],bounds=([mid-5,0,-1],[mid+5,6,1.5]),loss='soft_l1',f_scale=.2,max_nfev=35)
                err=float(np.mean(np.minimum(abs(predict(sol.x)-samples[:,2]),2)))
                models.append((err,dict(origin=corner[0].tolist(),axis=axis.tolist(),start=float(projected.min()),span=float(span),bays=count,params=sol.x.tolist())))
    return min(models,key=lambda pair:pair[0])[1]


def predict(model,xy):
    t=((xy-model['origin'])@model['axis']-model['start'])/model['span']
    base,amp,phase=model['params']
    return base+amp*(1-abs(2*((t*model['bays']+phase)%1)-1))


def main():
    base=Path('build/li-ka-pulse-surface')
    manifest=json.loads((base/'manifest.json').read_bytes())
    sc=trimesh.load_scene(base/'campus.glb',process=False)
    grid=Grid()
    cases=[]
    for fid,poly,tags in load_map(grid,Path('.cache/osm'))[0]:
        if tags.get('building')!='greenhouse':
            continue
        site=poly.intersection(grid.polygon).buffer(-.35)
        surveys=[]
        for f in FLIGHTS:
            file=Path('build/li-ka-roof-returns')/(fid+'-'+f+'-roof.npz')
            if not file.exists():
                np.savez_compressed(file,points=extract(grid,site,f,classes=tuple(range(32))))
            surveys.append(cells(np.load(file)['points']))
        new,held=surveys
        model=fit(new,poly.minimum_rotated_rectangle)
        node=next(n for n in sc.graph.nodes_geometry if '_'+fid+'_' in n and n.endswith('_building'))
        tr,key=sc.graph[node];off=tr[:3,3]+manifest['assembled_origin_east_up_south_m']
        current=mesh_heights(sc.geometry[key],held[:,:2]-off[[0,2]])+off[1]
        valid=np.isfinite(current)
        def stats(y):
            err=abs(y[valid]-held[valid,2])
            return dict(mae=float(np.mean(err)),median=float(np.median(err)),p90=float(np.quantile(err,.9)))
        cases.append(dict(id=fid,node=node,primary_cells=len(new),held_cells=int(valid.sum()),fit=model,before=stats(current),candidate=stats(predict(model,held[:,:2]))))
    print(json.dumps(cases,indent=2))


if __name__=='__main__':
    main()
