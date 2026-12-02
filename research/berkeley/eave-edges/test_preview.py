"""Target edge support, discontinuity gaps and quantization at a strip endpoint."""

import numpy as np
import shapely
import trimesh
from preview import METHODS, audit, build_edge, plane
from preview_grade import outline, surface_report

EDGE = {
    "id": "sample",
    "parent": "b",
    "start": [1000, 1000],
    "axis": [1, 0],
    "outward": [0, -1],
    "length_m": 20,
}


def test_real_gap_after_height_jump_and_one_weld():
    fits = {
        2: np.array([0, 0, 15]),
        5: np.array([0, 0, 15.08]),
        8: np.array([0, 0, 18.0]),
    }
    meshes, seams, cells = build_edge(
        EDGE, fits, dict(zip(METHODS, [0, 0.45, -0.5], strict=True))
    )
    scene = trimesh.Scene()
    scene.add_geometry(meshes["zero"], geom_name="sample", node_name="sample")
    result = audit(scene, {"sample": EDGE}, {"sample": (cells, seams)}, "zero")
    assert result["shared_3d_seams"] == 1
    assert result["discontinuities_separated"] == 1
    assert np.isclose(result["min_deliberate_gap_m"], 0.20)


def test_exterior_line_survives_float_endpoint_but_a_real_gap_does_not():
    plan = shapely.Polygon(
        [[1002, 1002.75], [1002, 999.5], [1004.99998, 999.5], [1005.00002, 1002.75]]
    )
    assert outline(plan, EDGE, 5, 0) < 0
    assert np.isclose(outline(plan, EDGE, 5), 0.5)
    assert outline(plan, EDGE, 5.1) is None


def test_absent_ground_abstains_and_new_height_coverage_scored_separately():
    raw = np.zeros((20, 6))
    raw[:, 1] = np.linspace(-3, 3, 20)
    raw[:, 2] = 14.0
    raw[:, 4:] = 1
    fit, reason = plane(raw, 5.0, 0.0)
    assert fit is None and reason == "missing_interior_or_observed_ground"
    result = surface_report([[0.1, 0.1, 0.1], [np.nan, 1.5, 1.5], [0.6, 0.6, np.nan]])[
        "methods"
    ][METHODS[2]]
    assert result["common_mae_m"] == 0.1 and result["newly_covered_p90_m"] == 1.5
    assert result["gained_vs_zero"] == 1 and result["lost_vs_zero"] == 1
