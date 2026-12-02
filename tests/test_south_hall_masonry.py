import numpy as np
import trimesh

from worldblox.south_hall_masonry import DEPTH, REPEAT, wall_mesh


def test_window_crosses_brick_tile_seams_and_preserves_a_real_opening():
    # The opening straddles a repeat seam in both UV directions.
    ring = [
        [1.45, 0.85, 0],
        [2.28, 0.85, 0],
        [2.28, 1.92, 0],
        [1.86, 2.15, 0],
        [1.45, 1.92, 0],
    ]
    mesh = wall_mesh(
        np.array([0.0, 0.0]),
        np.array([2.3 * REPEAT, 0.0]),
        np.array([0.0, 1.0]),
        0,
        3.8,
        [{"outline_xyz_m": ring}],
    )
    payload = trimesh.Scene(mesh).export(file_type="glb")
    import io

    scene = trimesh.load_scene(io.BytesIO(payload), file_type="glb", process=False)
    wall = next(iter(scene.geometry.values()))
    assert wall.visual.uv.min() >= 0 and wall.visual.uv.max() <= 1
    origins = [[1.75, 1.5, 1.0], [0.3, 1.5, 1.0]]
    hits, ray, _ = wall.ray.intersects_location(origins, [[0, 0, -1]] * 2)
    assert set(ray) == {1}
    np.testing.assert_allclose(sorted(hits[:, 2]), [-DEPTH, 0], atol=1e-5)
    wall.merge_vertices(merge_norm=True, merge_tex=True)
    assert wall.is_volume
