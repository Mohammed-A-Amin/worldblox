"""Screen mapped inner rings for elevated vegetation and check prior-flight support."""
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

from worldblox.canopy import infer_survey_canopy
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers


def evidence(base):
    grid=Grid(json.loads((base/'manifest.json').read_bytes())['bounds_wsen'])
    buildings,scenery,_=load_map(grid,Path('.cache/osm'))
    survey=prepare_survey(grid,Path('.cache/worldblox'))
    _,report=infer_survey_canopy(grid,survey,buildings,scenery)
    rows=[]
    for fid,poly,tags in buildings:
        for i,ring in enumerate(poly.interiors):
            inner=Polygon(ring).buffer(-1).intersection(shapely.box(0,0,grid.width,grid.height))
            if inner.is_empty:
                continue
            xy=raster_centers(inner.bounds,1,(.5,.5))
            xy=xy[shapely.contains_xy(inner,*xy.T)]
            if not len(xy):
                continue
            h=survey.surface(*xy.T)-survey.ground(*xy.T)
            older=survey.reference_surface(*xy.T)-survey.reference_ground(*xy.T)
            red=survey.color(*xy.T)[:,0].astype(float)
            nir=survey.nir(*xy.T).astype(float)
            green=(nir+red>0)&(nir-red>=.3*(nir+red))
            mask=green&(h>=3)&(h<=45)
            candidates=[c for c in report['accepted'] if inner.contains(shapely.Point(c['east_south_m']))]
            rows.append(dict(feature=fid,name=tags.get('name'),ring=i,sites=len(h),green=int(green.sum()),
                elevated_green=int(mask.sum()),older_observed=int(np.isfinite(older[mask]).sum()),
                older_also_elevated=int((older[mask]>=3).sum()),crowns=candidates))
    return rows


if __name__=='__main__':
    rows=evidence(Path('build/berkeley-campus-brick-paving'))
    print(json.dumps(rows,indent=2))
