import numpy as np

from worldblox.terrain import TerrainFaces, ground_grid
from worldblox.terrain_fit import fit_posts, raster_centers


def test_fit_uses_same_triangle_diagonals_and_preserves_the_rim():
    bounds = (0, 0, 16, 12)
    base = np.zeros((4, 5))
    ref = base.copy()
    ref[1:-1, 1:-1] = [[1, -2, 3], [-1, 2, -1]]
    xy = raster_centers(bounds, 0.25, (0.125, 0.125))
    measured = TerrainFaces(bounds, ref).height(xy)
    result = fit_posts(bounds, base, xy, measured, robust=False)
    np.testing.assert_allclose(result, ref, atol=0.07)
    np.testing.assert_array_equal(result[[0, -1]], base[[0, -1]])
    np.testing.assert_array_equal(result[:, [0, -1]], base[:, [0, -1]])


def test_sparse_observations_and_outliers_cannot_move_an_unrelated_post():
    base = np.zeros((5, 5))
    xy = np.tile([1, 1], (12, 1))
    noisy = [0.4] * 9 + [30, float("nan"), 0.4]
    robust = fit_posts((0, 0, 4, 4), base, xy, noisy)
    naive = fit_posts((0, 0, 4, 4), base, xy, noisy, robust=False)
    assert abs(robust[1, 1] - 0.4) < 0.1
    assert naive[1, 1] > 2.0
    assert np.count_nonzero(robust) == 1
    unchanged = fit_posts((0, 0, 4, 4), base, [[5, 5], [1, 1]], [11, float("nan")])
    np.testing.assert_array_equal(base, unchanged)


def test_adjacent_fitted_tiles_agree_with_a_partial_edge():
    class Survey:
        def ground(self, x, z):
            return np.sin(x + z)

        def ground_observations(self, bounds):
            xy = raster_centers(bounds, 0.5, (0.25, 0.25))
            return xy, self.ground(*xy.T)

    survey = Survey()
    bounds = (0, 0, 13.44, 12.14)
    x, z, left = ground_grid(bounds, survey, fit_ground=True)
    right = ground_grid((13.44, 0, 23.91, 12.14), survey, fit_ground=True)[2]
    np.testing.assert_array_equal(left[:, -1], right[:, 0])
    assert np.max(abs(left[1:-1, 1:-1] - survey.ground(x, z)[1:-1, 1:-1])) > 0.01
