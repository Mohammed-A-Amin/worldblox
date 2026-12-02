"""Trial a bounded terrain adjustment around mapped retaining walls with worldwide inputs."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import shapely
from scipy.spatial import cKDTree
from stations import stations

from worldblox.build import compile_region
from worldblox.buildings import DEFAULT_POLICY
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.terrain import ground_grid

parser = argparse.ArgumentParser()
parser.add_argument("--preserve-stairs", action="store_true")
protected = parser.parse_args().preserve_stairs
variant = "protected" if protected else "berkeley"
grid = Grid()
rows = stations(Path("build/global-feature-inventory/berkeley"), grid)
xy = np.array([r["center"] for r in rows])
left = np.array([r["left"] for r in rows])
index = cKDTree(xy)
survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
a, b = xy + 1.5 * left, xy - 1.5 * left
deficit = np.clip(0.5 - (survey.ground(*a.T) - survey.ground(*b.T)), 0, 1)


def adjusted(bounds, survey, **kw):
    x, z, y = ground_grid(bounds, survey, **kw)
    pts = np.column_stack((x.ravel(), z.ravel()))
    distance, idx = index.query(pts)
    signed = np.sum((pts - xy[idx]) * left[idx], axis=1)
    offset = (
        0.5
        * deficit[idx]
        * np.clip(signed / 1.5, -1, 1)
        * np.clip((7 - distance) / 3, 0, 1)
    )
    if protected:
        # A conservative terrain-cell diagonal, applied in world coordinates across seams.
        offset[shapely.dwithin(shapely.points(pts), stairs, 6.4)] = 0.0
    return x, z, y + offset.reshape(y.shape)


features, scenery, sources = load_map(grid, Path(".cache/osm"))
stairs = shapely.union_all([f.geometry for f in scenery.features if f.kind == "steps"])
sources["retaining_wall_trial"] = (
    "OSM oriented centerlines; 0.5 m target relief across 3 m, maximum 0.5 m post adjustment, 7 m support."
)
with patch("worldblox.build.ground_grid", adjusted):
    compile_region(
        grid,
        survey,
        features,
        scenery,
        sources,
        (Path("build/retaining-wall-profile") / variant),
        DEFAULT_POLICY,
        registered_facades=False,
    )
