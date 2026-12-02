import numpy as np
import shapely
from shapely.geometry import LineString, box

from worldblox.mapdata import Feature, Scenery
from worldblox.terrain import TerrainFaces, ground_grid
from worldblox.terrain_fit import raster_centers


def test_fit_preserves_stairs_bridges_and_shared_material_crossings_only():
    bounds = (0, 0, 60, 60)

    class Survey:
        def ground(self, x, z):
            return np.zeros_like(x, dtype=float)

        def ground_observations(self, bounds):
            xy = raster_centers(bounds, 0.5, (0.25, 0.25))
            return xy, np.full(len(xy), 0.8)

    features = []
    for n, (kind, material, ends) in enumerate(
        (
            ("steps", "concrete", [(5, 5), (15, 5)]),
            ("bridge", "wood", [(35, 5), (45, 5)]),
            ("road", "concrete", [(5, 30), (55, 30)]),
        )
    ):
        line = LineString(ends)
        features.append(Feature(str(n), kind, material, line.buffer(1), {}, line))
    features.extend(
        [
            Feature("concrete wall", "wall", "concrete", box(8, 27, 12, 34), {}),
            Feature("brick wall", "wall", "brick", box(40, 27, 44, 34), {}),
        ]
    )
    scenery = Scenery(
        features, shapely.STRtree([f.geometry for f in features]), box(*bounds)
    )
    survey = Survey()
    base = ground_grid(bounds, survey)[2]
    fitted = ground_grid(bounds, survey, fit_ground=True)[2]
    safe = ground_grid(bounds, survey, route_scenery=scenery)[2]
    points = np.array([[10, 5], [40, 5], [10, 30], [42, 30], [53, 53]])
    original, unconstrained, guarded = [
        TerrainFaces(bounds, field).height(points) for field in (base, fitted, safe)
    ]
    assert np.all(unconstrained > 0.5)
    np.testing.assert_array_equal(guarded[:3], original[:3])
    np.testing.assert_array_equal(guarded[3:], unconstrained[3:])
    np.testing.assert_array_equal(safe[0], base[0])


def test_empty_region_keeps_the_existing_fit():
    class Survey:
        def ground(self, x, z):
            return x * z * 0.01

        def ground_observations(self, bounds):
            xy = raster_centers(bounds, 0.5, (0.25, 0.25))
            return xy, self.ground(*xy.T)

    bounds = (0, 0, 14, 12)
    scenery = Scenery([], shapely.STRtree([]), box(*bounds))
    survey = Survey()
    np.testing.assert_array_equal(
        ground_grid(bounds, survey, fit_ground=True)[2],
        ground_grid(bounds, survey, route_scenery=scenery)[2],
    )
