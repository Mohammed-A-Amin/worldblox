"""Protect wall/roof seams, unsupported corners and bounded interior updates."""

import numpy as np
import trimesh
from shell_trial import correction, shell_geometry


def test_uv_split_box_seams_lock_both_render_copies():
    original = trimesh.creation.box((5, 3, 4))
    # glTF render vertices can be separate per face while representing one physical shell.
    duplicated = trimesh.Trimesh(
        original.vertices[original.faces].reshape(-1, 3),
        np.arange(3 * len(original.faces)).reshape(-1, 3),
        process=False,
    )
    welded, eligible, _ = shell_geometry(duplicated)
    assert welded.is_volume and welded.is_winding_consistent
    assert not eligible.any()


def test_only_supported_interior_moves_capped_with_corner_and_wall_locked():
    xyz = np.array([[6, 10, 1], [6, 10, 0.2], [1, 10, 1], [7, 10, 1.25], [6, 10, 2.1]])
    mesh = trimesh.Trimesh(xyz, [], process=False)
    patch = trimesh.Trimesh(
        [[0, 10.7, 0], [10, 10.7, 0], [10, 10.7, 2], [0, 10.7, 2]],
        [[0, 2, 1], [0, 3, 2]],
        process=False,
    )
    scene = trimesh.Scene()
    scene.add_geometry(patch, geom_name="edge", node_name="edge")
    edge = {
        "id": "edge",
        "start": [0, 0],
        "axis": [1, 0],
        "outward": [0, -1],
        "length_m": 12,
    }
    shifts, hits = correction(
        mesh, xyz, np.array([True, True, True, False, True]), [edge], {"edge": 0}, scene
    )
    assert hits == 1
    assert np.array_equal(shifts, [0.4, 0, 0, 0, 0])


def test_adverse_tail_includes_gains_and_zero_changes_in_common_denominator():
    from shell_grade import scores

    # One true gain, one harm, one geometrically untouched site and one missing site.
    paired = np.array([[0.4, 0.1], [0.03, 0.33], [0.7, 0.7], [np.nan, np.nan]])
    summary = scores(paired, tails=True)
    assert summary["observed"] == 4 and summary["common"]["n"] == 3
    changed = summary["physically_changed"]
    assert changed["n"] == 2 and changed["harmed_over_025m"] == 1
    assert np.isclose(changed["max_adverse_increase_m"], 0.30)
    assert np.isclose(changed["adverse_increase_p95_m_including_zeros"], 0.285)
