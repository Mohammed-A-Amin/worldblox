"""Grade a service junction through build_scenery and count affected Berkeley footways."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import shapely

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import Scenery, _footway_service_surface, build_scenery, load_map
from worldblox.survey import prepare_survey


def run(package, output, joint):
    manifest = json.loads((package/'manifest.json').read_text())
    grid = Grid(manifest['bounds_wsen'], manifest['tile_size_m'])
    _, scenery, _ = load_map(grid, Path('.cache/osm'))
    screened = [f for f in scenery.features if f.tags.get('highway') == 'footway' and grid.polygon.intersects(f.geometry)]
    affected = {}
    for f in screened:
        shape = f.geometry.intersection(grid.polygon)
        lost = shape.area - _footway_service_surface(f, scenery, shape).area
        if lost > 1e-6:
            affected[f.id] = lost
    survey = prepare_survey(grid, Path('.cache/worldblox'))
    tile, = [t for t in grid.tiles() if t.polygon.contains(shapely.Point(joint))]
    nearby = [f for f in scenery.features if f.kind == 'road' and f.geometry.distance(shapely.Point(joint)) < .01]
    sample = Scenery(nearby, shapely.STRtree([f.geometry for f in nearby]), tile.polygon)
    axis = np.arange(-4, 4.01, .05)
    xy = joint + np.stack(np.meshgrid(axis,axis), axis=-1).reshape(-1,2)
    def heights():
        meshes = dict(build_scenery(sample, tile.polygon, survey))
        return np.array([mesh_heights(meshes[name],xy) for name in ('asphalt','concrete')])
    with patch('worldblox.mapdata._footway_service_surface', lambda f, s, p: p):
        before = heights()
    after = heights()
    both = np.isfinite(before).all(0)
    top1, top2 = np.fmax(*before), np.fmax(*after)
    data = dict(screened=len(screened), area_removed_per_way_m2=affected, sample_points=len(xy),
                local_features=[f.id for f in nearby], double_before=int(both.sum()),
                double_after=int(np.isfinite(after).all(0).sum()),
                coverage_changes=int(np.count_nonzero(np.isfinite(top1)!=np.isfinite(top2))),
                max_top_change_m=float(np.nanmax(abs(top1-top2))))
    output.write_text(json.dumps(data,indent=2)+'\n')
    print({k:v if k!='area_removed_per_way_m2' else len(v) for k,v in data.items()})


if __name__ == '__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),np.asarray(sys.argv[3:5],dtype=float))
