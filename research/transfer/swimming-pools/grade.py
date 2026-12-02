"""Grade mapped water surfaces per metre against each flight and the complete export."""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers


def samples(poly):
    xy=raster_centers(poly.bounds,1,(.5,.5))
    return xy[shapely.contains_xy(poly,*xy.T)]


def grade(base):
    m=json.loads((base/'manifest.json').read_bytes())
    grid=Grid(m['bounds_wsen']);_,sc,_=load_map(grid,Path('.cache/osm'))
    survey=prepare_survey(grid,Path('.cache/worldblox'))
    origin=np.array(m['assembled_origin_east_up_south_m'])
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    entries=[]
    for n in scene.graph.nodes_geometry:
        t,k=scene.graph[n];mesh=scene.geometry[k];off=origin+t[:3,3]
        assert np.allclose(t[:3,:3],np.eye(3))
        entries.append((n,mesh,off,shapely.box(*(mesh.bounds[:,[0,2]]+off[[0,2]]).ravel())))
    rows={}
    for f in sc.features:
        if f.tags.get('leisure')!='swimming_pool':continue
        xy=samples(f.geometry.buffer(-.4))
        water=np.full(len(xy),np.nan);others=water.copy()
        for n,mesh,off,bounds in entries:
            if not bounds.intersects(f.geometry):continue
            z=mesh_heights(mesh,xy-off[[0,2]])+off[1]
            if '_water_' in n or '_pool_water_' in n:water=np.fmax(water,z)
            else:others=np.fmax(others,z)
        row=dict(sites=len(xy),tag=f.tags.get('location'),water=int(np.isfinite(water).sum()),
                 exposed=int((water>=others-.001).sum()))
        for k,h in [('water',water),('other',others),('newer',survey.surface(*xy.T)),('older',survey.reference_surface(*xy.T))]:
            ok=np.isfinite(h)
            row[k+'_elevation_quantiles_m']=np.quantile(h[ok],[.1,.5,.9]).tolist() if ok.any() else []
            if k in ('newer','older'):
                use=ok&np.isfinite(water)
                row[k+'_pairs']=int(use.sum())
                row[k+'_water_mae_m']=float(np.abs(water[use]-h[use]).mean()) if use.any() else None
        rows[f.id]=row
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path)
    print(json.dumps(grade(p.parse_args().base),indent=2))
