"""Check geographic registration on horizontal control and ambiguous selections."""

import numpy as np
import pytest
from registration import similarity


def test_similarity_recovers_scale_and_orientation_from_planar_control():
    p = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 4.0], [3.0, 0.0, 4.0]])
    expected = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    target = 2.7 * p @ expected + [113.0, 54.0, 89.0]
    r, s, t = similarity(p, target)
    assert np.linalg.det(r) == pytest.approx(1)
    assert s == pytest.approx(2.7)
    np.testing.assert_allclose(s * p @ r + t, target)


def test_collinear_ground_reference_cannot_establish_an_upright_frame():
    p = np.array([[0.0, 2.0, 1.0], [1.0, 2.0, 1.0], [3.0, 2.0, 1.0]])
    with pytest.raises(ValueError, match="Collinear"):
        similarity(p, p)
