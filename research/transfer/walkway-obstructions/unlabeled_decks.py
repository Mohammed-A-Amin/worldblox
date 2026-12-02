"""Screen unlabelled mapped paths for a surveyed surface shared with the building top."""
import json
from pathlib import Path

import numpy as np
import shapely

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def run():
    grid=Grid();cache=Path('.cache')
    survey=prepare_survey(grid,cache/'worldblox')
    buildings,scene,_=load_map(grid,cache/'osm',building_passages=True)
    tree=shapely.STRtree([p for _,p,_ in buildings]);result=[]
    for f in scene.features:
        l=f.centerline;t=f.tags
        if l is None or t.get('highway') not in ('footway','path','pedestrian') or 'level' in t:continue
        if any(t.get(k,'no')!='no' for k in ('covered','bridge','tunnel','indoor')):continue
        for i in tree.query(l,predicate='intersects'):
            fid,poly,tags=buildings[i]
            inside=l.intersection(poly.buffer(-.40))
            if inside.length<3 or l.difference(poly).length<4:continue
            area=poly.buffer(4)
            xy,h=survey.surface_observations(area.bounds)
            route=shapely.contains_xy(l.buffer(1.25),*xy.T)
            exterior=route & shapely.contains_xy(area.difference(poly.buffer(.35)),*xy.T) & np.isfinite(h)
            ground=survey.observed_ground(*xy.T)
            exposed=exterior & (abs(h-ground)<.35)
            ref=h[exposed]
            if len(ref)<4:continue
            z=float(np.median(ref))
            outer=exposed & (abs(h-z)<.40)
            corridor=route & shapely.contains_xy(poly.buffer(-.4),*xy.T)
            region=shapely.contains_xy(poly.buffer(-.25),*xy.T)
            def fraction(mask):
                return float(np.mean(abs(h[mask]-z)<.40)) if mask.any() else 0.
            result.append(dict(way=f.id,building=fid,name=tags.get('name'),exposed_ground_cells=len(ref),level_m=z,
                               approach_support=int(outer.sum()),route_agreement=fraction(corridor),building_agreement=fraction(region),
                               median_ground_offset_m=float(z-np.median(survey.ground(*xy[region].T))) if region.any() else None))
    return result


if __name__=='__main__':print(json.dumps(run(),indent=2))
