import io
import unittest

import laspy
import numpy as np

from worldblox.grid import Grid
from worldblox.survey import HALO, Survey, _fill_ground, _mercator, _reduce_node, _shape


class SurveyTests(unittest.TestCase):
    def test_surface_uses_first_returns_and_excludes_withheld_and_noise(self):
        grid = Grid()
        x, y = _mercator(*grid.lonlat(4.5, 7.5))
        header = laspy.LasHeader(point_format=6, version="1.4")
        header.offsets = np.array([x, y, 0.0])
        cloud = laspy.LasData(header)
        cloud.x, cloud.y = np.full(6, x), np.full(6, y)
        cloud.z = [10.0, 20.0, 90.0, 15.0, 40.0, 60.0]
        cloud.classification = [2, 1, 18, 1, 1, 1]
        cloud.withheld = [0, 0, 0, 0, 0, 1]
        cloud.return_number = [1, 1, 1, 1, 2, 1]
        output = io.BytesIO()
        cloud.write(output)
        ids, top, second, counts, gid, sums, gcounts, *_ = _reduce_node(
            grid, (x - 8, y - 8, x + 8, y + 8), _shape(grid), output.getvalue()
        )
        self.assertEqual(ids.tolist(), gid.tolist())
        self.assertEqual((top.item(), second.item(), counts.item()), (20.0, 15.0, 3))
        self.assertEqual((sums.item(), gcounts.item()), (10.0, 1))

    def test_unobserved_cells_remain_missing_in_measurements(self):
        grid = Grid()
        shape = (2 * HALO + 2, 2 * HALO + 2)
        ground = np.full(shape, 10.0, dtype="float32")
        surface = ground.copy()
        ref = np.full(shape, 17.0, dtype="float32")
        ground[HALO, HALO] = np.nan
        surface[HALO, HALO] = np.nan
        west, north = grid.lonlat(0, 0)
        photo = np.array([[[40, 80, 100, 200]]], dtype=np.uint8)
        survey = Survey(
            grid,
            ground,
            surface,
            ground.copy(),
            ref,
            photo,
            (west, north, 0.001, 0.001),
            {},
        )
        self.assertTrue(np.isnan(survey.surface(0.5, 0.5)))
        self.assertTrue(np.isnan(survey.observed_ground(0.5, 0.5)))
        self.assertAlmostEqual(float(survey.ground(0.5, 0.5)), 10.0, places=5)
        self.assertEqual(float(survey.reference_surface(0.5, 0.5)), 17.0)
        self.assertEqual(survey.color(0.5, 0.5).tolist(), [40, 80, 100])
        self.assertEqual(survey.nir(0.5, 0.5).item(), 200)
        self.assertEqual(
            survey.color([-200, 0.5], [0.5, 0.5]).tolist(), [[0, 0, 0], [40, 80, 100]]
        )

    def test_missing_ground_does_not_become_fictitious_flat_terrain(self):
        with self.assertRaisesRegex(ValueError, "No measured ground"):
            _fill_ground(np.full((4, 4), np.nan, dtype="float32"))
