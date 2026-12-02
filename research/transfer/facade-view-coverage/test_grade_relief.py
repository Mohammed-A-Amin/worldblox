"""Wall-normal sections retain ordinary faces and separately report edge-on surfaces."""

import numpy as np
from grade_relief import intersect


def test_mixed_faces_retain_depth_and_classify_physical_area():
    triangles = np.array(
        [
            [[0, 0, 1], [1, 0, 2], [0, 1, 3]],
            [[0, 0, 0], [1, 0, 0], [0, 0, 1]],
            [[0, 0, 0], [0.5, 0, 0.5], [1, 0, 1]],
        ],
        float,
    )
    sites = np.array([[0.2, 0.2], [0.4, 0], [1.0, 1.0]])
    audit = {}
    actual, duplicates = intersect(triangles, sites, diagnostics=audit)
    reference, _ = intersect(triangles[:1], sites)
    np.testing.assert_allclose(reference, actual, equal_nan=True)
    np.testing.assert_allclose(actual[:2], [1.6, 1.4])
    assert np.isnan(actual[2]) and duplicates == 0
    assert audit["skipped_by_projected_area"] == 2
    assert (
        audit["true_3d_degenerate"] == 1 and audit["edge_on_with_positive_3d_area"] == 1
    )
    assert [
        (f["face_index"], f["true_3d_area_m2"]) for f in audit["skipped_faces"]
    ] == [(1, 0.5), (2, 0)]
    assert audit["skipped_total_3d_area_m2"] == 0.5


def test_edge_only_does_not_create_a_hit_even_exactly_on_the_line():
    face = np.array([[[0, 0, 0], [1, 0, 0], [0, 0, 1]]], float)
    audit = {}
    results, duplicate = intersect(
        face, np.array([[0.3, 0], [0.3, 0.2]]), diagnostics=audit
    )
    assert np.isnan(results).all() and duplicate == 0
    assert audit["triangles_total"] == audit["skipped_by_projected_area"] == 1
    assert audit["true_3d_degenerate"] == 0
    no_sites = {}
    intersect(face, np.empty((0, 2)), diagnostics=no_sites)
    assert no_sites == audit


def test_oblique_audit_keeps_a_true_vertical_wall_and_checks_collinear_soup():
    from types import SimpleNamespace

    import trimesh
    from grade_free_space import physical

    vertices = np.array(
        [
            [0.2, 0, 0],
            [0.2, 1, 0],
            [0.2, 0, 1],
            [0.1, 0.2, -0.4],
            [0.2, 0.2, 0.2],
            [0.3, 0.2, 0.8],
        ]
    )
    rays = np.array([[0.2, 0, 1.2]])
    rays /= np.linalg.norm(rays)
    origin = np.array([0.0, 0.2, -1.0])
    # Repeat one vertex for an exact no-area triangle in the submitted stream.
    for faces, expected in [
        ([[0, 1, 2], [3, 3, 5]], np.sqrt(1.48)),
        ([[3, 3, 5]], np.inf),
    ]:
        node = trimesh.Trimesh(vertices, faces, process=False)
        scene = trimesh.Scene()
        scene.add_geometry(node, node_name="patch", geom_name="patch")
        patch = {
            "origin": [0, 0, 0],
            "methods": {"actual": {"triangles": len(faces), "node": "patch"}},
        }
        state = SimpleNamespace(patch=patch, basis=np.eye(3), start=origin)
        diagnostic = {}
        hit = physical(
            scene, state, "actual", rays, np.eye(3), cross_check_diagnostics=diagnostic
        )
        np.testing.assert_allclose(hit, [expected])
        assert diagnostic["actual"] == 1
