import hashlib
import json

import numpy as np
import pytest
from shapely.geometry import box

from worldblox.buildings import build_building
from worldblox.roof_fit import RoofGuides, fit_observed_roof, native_targets


class FlatSurvey:
    def __init__(self, roof=8):
        self.roof = roof

    def ground(self, x, z):
        return np.zeros(np.broadcast(x, z).shape)

    def surface(self, x, z):
        return self.ground(x, z) + self.roof

    def color(self, x, z):
        return np.broadcast_to([120, 120, 120], np.shape(x) + (3,))

    def nir(self, x, z):
        return np.full(np.broadcast(x, z).shape, 80)


def test_fitted_roof_moves_towards_measurement_without_changing_floor_or_faces():
    footprint = box(0, 0, 25, 25)
    survey = FlatSurvey(8)
    pieces, _ = build_building(footprint, {}, FlatSurvey(7))
    mesh = pieces[0][1]
    fitted, report = fit_observed_roof(mesh, footprint, survey)
    n = len(mesh.vertices) // 2
    assert report["status"] == "fitted" and report["corroborated_native_sites"] == 0
    assert np.median(abs(fitted.vertices[:n, 1] - 8)) < np.median(
        abs(mesh.vertices[:n, 1] - 8)
    )
    np.testing.assert_array_equal(fitted.vertices[n:], mesh.vertices[n:])
    np.testing.assert_array_equal(fitted.faces, mesh.faces)
    np.testing.assert_array_equal(fitted.vertices[:, [0, 2]], mesh.vertices[:, [0, 2]])
    np.testing.assert_array_equal(fitted.visual.face_colors, mesh.visual.face_colors)


def test_missing_evidence_and_floating_native_plane_preserve_observations():
    footprint = box(0, 0, 25, 25)
    pieces, _ = build_building(footprint, {}, FlatSurvey(8))
    mesh = pieces[0][1]
    for survey, reason in [
        (FlatSurvey(np.nan), "insufficient_observed_surface"),
        (FlatSurvey(8), "no_vegetation_screen"),
    ]:
        if reason == "no_vegetation_screen":
            survey.nir = lambda x, z: None
        assert fit_observed_roof(mesh, footprint, survey)[0] is mesh
        assert fit_observed_roof(mesh, footprint, survey)[1]["status"] == reason
    xy = np.mgrid[2:8, 5:11].reshape(2, -1).T
    measured = np.full(len(xy), 8.2)
    z, n = native_targets(xy, measured, mesh)
    assert n == len(xy)
    np.testing.assert_allclose(z, 8)
    mesh.apply_translation([0, 20, 0])
    z, n = native_targets(xy, measured, mesh)
    assert n == 0
    np.testing.assert_array_equal(z, measured)


def test_native_guide_rejects_changed_source_or_geometry(tmp_path):
    (tmp_path / "models").mkdir()
    p = tmp_path / "models" / "w1.glb"
    mesh = build_building(box(0, 0, 18, 18), {}, FlatSurvey())[0][0][1]
    mesh.export(p)
    source = {"responses_sha256": {"url": "osm"}}
    survey = FlatSurvey()
    survey.provenance = {
        "primary_lidar": {"snapshot_manifest_sha256": "survey"},
        "naip": {"sha256": "image"},
    }
    row = {"status": "exported", "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "construction_snapshot": {"map": {"url": "osm"}, "survey": "survey"},
                "imagery_sha256": "image",
                "origin": [5, 2, 3],
                "features": {"w1": row},
            }
        )
    )
    with pytest.raises(ValueError, match="grid"):
        RoofGuides(tmp_path, source, survey, [5, 2, 2])
    guide = RoofGuides(tmp_path, source, survey, [5, 2, 3])
    assert guide.get("unknown") is None
    np.testing.assert_allclose(
        guide.get("w1").bounds, mesh.bounds + [5, 2, 3], atol=1e-5
    )
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        guide.get("w1")


def test_planar_selection_uses_supplied_cells_and_preserves_foundation():
    import trimesh
    from worldblox.roof_fit import select_planar_shell

    footprint = box(0, 0, 18, 18)
    original = build_building(footprint, {}, FlatSurvey())[0][0][1]
    floor = original.bounds[0, 1]
    native = trimesh.creation.box([18, 8, 18])
    native.apply_translation([9, floor + 5, 9])
    xy = np.array([(x + 0.5, z + 0.5) for x in range(18) for z in range(18)])
    measured = np.c_[xy, np.full(len(xy), floor + 9)]
    fitted, result = select_planar_shell(original, native, footprint, None, measured)
    assert result["status"] == "selected"
    assert fitted.bounds[0, 1] == floor
    assert fitted.bounds[1, 1] == native.bounds[1, 1]
    np.testing.assert_allclose(native.bounds[0, 1], floor + 1)
    same, result = select_planar_shell(original, native, footprint, None, measured[:5])
    assert same is original and result["status"] == "insufficient_roof_observations"
