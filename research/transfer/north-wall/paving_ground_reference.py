"""Screen ordinary mapped pavement against independent flight ground raster cells."""
import json
from pathlib import Path
import sys
import numpy as np
import shapely
import trimesh
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.experiment import mesh_heights


def screen(base):
    manifest=json.loads((base/'manifest.json').read_bytes())
    origin=np.array(manifest['assembled_origin_east_up_south_m'])
    grid=Grid(manifest['bounds_wsen'])
    _,scenery,_=load_map(grid,Path('.cache/osm'))
    survey=prepare_survey(grid,Path('.cache/worldblox'))
    scene=trimesh.load_scene(base/'campus.glb',process=False)
    rows=[]
    for t in grid.tiles():
        xmin,zmin,xmax,zmax=t.bounds
        xx,zz=np.meshgrid(np.arange(np.ceil(xmin/4)*4+.5,xmax,4),
                          np.arange(np.ceil(zmin/4)*4+.5,zmax,4))
        xy=np.column_stack([xx.ravel(),zz.ravel()])
        candidates=scenery.index.query(shapely.points(xy),predicate='within')
        groups={}
        for p,i in candidates.T:
            groups.setdefault(p,[]).append(scenery.features[i])
        cells={}
        for p,features in groups.items():
            roads=[f for f in features if f.kind in ('road','steps','bridge')]
            if len(roads)!=1:continue
            f=roads[0]
            if (f.kind!='road' or f.tags.get('layer','0')!='0' or
                f.tags.get('tunnel','no')!='no' or f.material not in ('concrete','asphalt','pavers','brick')):continue
            if not f.geometry.covers(shapely.Point(xy[p]).buffer(.7)):continue
            mode='walk' if f.tags.get('highway') in ('footway','pedestrian','path') else 'other_road'
            cells.setdefault((f.material,mode),[]).append(p)
        for (mat,mode),indices in cells.items():
            pos=xy[indices];height=np.full(len(pos),np.nan)
            for node in scene.graph.nodes_geometry:
                if node.startswith(f'{t.key}_{mat}_'):
                    transform,key=scene.graph[node];off=origin+transform[:3,3]
                    height=np.fmax(height,mesh_heights(scene.geometry[key],pos-off[[0,2]])+off[1])
            error=height-survey.reference_ground(*pos.T)
            rows.extend((mode,t.key,float(v)) for v in error if np.isfinite(v))
    summary={}
    for mode in ('walk','other_road'):
        subset=[r for r in rows if r[0]==mode];err=np.array([r[2] for r in subset])
        result={}
        for delta in (0,-.172):
            e=err+delta
            result[str(delta)]=dict(median_signed_m=float(np.median(e)),mae_m=float(np.mean(abs(e))),
                                    p90_absolute_m=float(np.quantile(abs(e),.9)))
        summary[mode]=dict(cells=len(err),tiles=len({r[1] for r in subset}),vertical_shift_m=result)
    return summary


if __name__=='__main__':print(json.dumps(screen(Path(sys.argv[1])),indent=2))
