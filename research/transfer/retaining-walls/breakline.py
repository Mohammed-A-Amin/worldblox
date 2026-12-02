"""Add a closed high-side soil wedge with a visible face at the mapped wall."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import shapely
from stations import mapped_walls

from worldblox.build import compile_region
from worldblox.buildings import DEFAULT_POLICY
from worldblox.grid import Grid
from worldblox.mapdata import _draped, _polygons, build_scenery, load_map
from worldblox.survey import prepare_survey
from worldblox.terrain import TerrainFaces

base = Path("build/global-feature-inventory/berkeley")
grid = Grid()
survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
features, scene, src = load_map(grid, Path(".cache/osm"))
walls = list(mapped_walls(base, grid))
# Preserve the actual extent of routes, buildings and open water under/along the bank.
protected = shapely.union_all(
    [p for _, p, _ in features]
    + [
        f.geometry
        for f in scene.features
        if f.kind in {"steps", "road", "bridge", "waterway"} or f.material == "water"
    ]
).buffer(0.10)
banks = []
for fid, line, t in walls:
    if not line.is_simple:
        continue
    # South-positive Z reverses the sign of a geographic left offset.
    high = line.buffer(-2.0, single_sided=True, join_style="bevel").difference(
        protected
    )
    if not high.is_empty:
        banks.append((fid, line, high))


def scenic(scenery, tile, survey, heights):
    parts = build_scenery(scenery, tile, survey, heights)
    terrain = TerrainFaces(tile.bounds, heights)
    used = shapely.GeometryCollection()
    for fid, line, bank in banks:
        if not bank.intersects(tile):
            continue
        region = bank.intersection(tile).difference(used)
        used = used.union(region)
        for p in _polygons(region):
            wedge = _draped(p, survey, 0, thickness=0.05, terrain=terrain)
            if wedge is None:
                continue
            half = len(wedge.vertices) // 2
            xy = wedge.vertices[:half][:, [0, 2]]
            # Taper to original grade on the back and at clipped route/building edges.
            dist = shapely.distance(shapely.points(xy), line)
            clear = shapely.distance(shapely.points(xy), protected)
            dz = 0.5 * np.clip(1 - dist / 2, 0, 1) * np.clip(clear / 0.40, 0, 1)
            wedge.vertices[:half, 1] += dz
            colors = np.tile([110, 130, 89, 255], (len(wedge.faces), 1))
            colors[abs(wedge.face_normals[:, 1]) < 0.1] = [135, 130, 121, 255]
            wedge.visual.face_colors = colors.astype(np.uint8)
            parts.append(("retained_soil", wedge))
    return parts


src["retained_soil_trial"] = (
    "Two metre strip on OSM upper side, tapering from estimated 0.5 m; roads, stairs, buildings and water excluded."
)
with patch("worldblox.build.build_scenery", scenic):
    compile_region(
        grid,
        survey,
        features,
        scene,
        src,
        Path("build/retaining-wall-profile/breakline"),
        DEFAULT_POLICY,
        registered_facades=False,
    )
