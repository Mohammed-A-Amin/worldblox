import numpy as np
from register import image_errors, similarity, tri
from scipy.spatial.transform import Rotation


def test_rigid_similarity_recovers_nonunit_scale_upright_and_translation():
    local = np.array([[1.5, 2, 4], [8, -1, 12], [3, 4, -2], [0, 5, 6]])
    rotation = Rotation.from_rotvec([0.2, -0.8, 0.6]).as_matrix()
    world = 6.2 * local @ rotation + [800.0, -305.0, 125.0]
    k, R, t = similarity(local, world)
    assert np.linalg.det(R) > 0
    np.testing.assert_allclose(k, 6.2)
    np.testing.assert_allclose(k * local @ R + t, world)


def test_triangulates_with_two_views_and_predicts_third():
    K = np.array([[302.0, 0, 190.0], [0, 307.0, 100.0], [0, 0, 1.0]])
    cameras = {
        i: K @ np.column_stack([np.eye(3), -np.asarray(c)])
        for i, c in enumerate([[0, 0, 0], [2, 1, 0], [-1, 1, 0]])
    }
    expected = [1.0, 2.0, 6.0]
    projected = {i: (P @ [*expected, 1]) for i, P in cameras.items()}
    clicks = {i: q[:2] / q[2] for i, q in projected.items()}
    result = tri(clicks, [0, 1], cameras)
    np.testing.assert_allclose(result, expected)
    assert image_errors(result, clicks, cameras)[2] < 1e-7
