import numpy as np
import trimesh
from shapely.geometry import Point, box

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.south_hall_roof import AXIS, CENTER, build_south_hall_roof


def test_closed_roof_and_dormer_banks_survive_export(tmp_path):
    grid = Grid()
    x, z = grid.project(*CENTER)
    center = np.array([x, z])
    axis = np.array(grid.project(*AXIS[1])) - grid.project(*AXIS[0])
    axis /= np.linalg.norm(axis)
    outward = np.array([-axis[1], axis[0]])
    meshes, _ = build_south_hall_roof(grid, box(x - 20, z - 30, x + 20, z + 30))
    scene = trimesh.Scene()
    for name, m in meshes:
        assert len(m.faces) <= 20_000
        assert np.isfinite(m.visual.uv).all()
        assert np.logical_and(m.visual.uv >= 0, m.visual.uv <= 1).all()
        scene.add_geometry(m, geom_name=name, node_name=name)
    path = tmp_path / "landmark-roof.glb"
    path.write_bytes(scene.export(file_type="glb"))
    loaded = trimesh.load(path, force="scene", process=False)
    for m in loaded.geometry.values():
        np.testing.assert_allclose(
            np.linalg.norm(m.vertex_normals, axis=1), 1.0, atol=1e-5
        )
        m.merge_vertices(merge_tex=True, merge_norm=True)
        assert m.is_watertight and m.is_winding_consistent
    glass = loaded.geometry["roof_glass"].split()
    positions = np.array([(m.bounds[0] + m.bounds[1]) / 2 for m in glass])
    station, depth = ((positions[:, [0, 2]] - center) @ np.stack((axis, outward)).T).T
    assert len(positions) == 31
    assert ((abs(station) < 12) & (depth > 8)).sum() == 8
    assert ((abs(station) < 12) & (depth < -7)).sum() == 7
    assert (station > 21).sum() == (station < -22).sum() == 4
    assert loaded.geometry["roof_slate"].visual.material.baseColorTexture is not None
    surface = mesh_heights(
        loaded.to_mesh(), np.array([center, center + outward * 9.60])
    )
    assert 112.7 < surface[0] < 113.4
    assert 107.0 < surface[1] < 107.5


def test_landmark_controls_outside_footprint_are_rejected():
    import pytest

    with pytest.raises(ValueError, match="outside"):
        build_south_hall_roof(Grid(), Point(0, 0).buffer(2))
