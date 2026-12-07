import hashlib
import json

import numpy as np
import pytest
from shapely.geometry import box

from worldblox.buildings import build_building
from worldblox.roof_fit import RoofGuides, fit_eave_levels, fit_observed_roof, native_targets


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


def test_eave_regularization_keeps_a_supported_step_and_the_shell_foundation():
    class SteppedSurvey(FlatSurvey):
        def surface(self, x, z):
            return np.where(x < 15.5, 8., 8.78)

    footprint = box(0, 0, 32, 14)
    mesh = build_building(footprint, {}, SteppedSurvey())[0][0][1]
    n = len(mesh.vertices)//2
    roof = mesh.vertices[:n]
    eave = (roof[:, 2] < .01) & (roof[:, 0] > .01) & (roof[:, 0] < 31.99)
    roof[eave, 1] += .31*np.cos(roof[eave, 0])
    updated, result = fit_eave_levels(mesh, footprint, SteppedSurvey(), {})
    assert result["status"] == "selected"
    assert any(np.allclose(run["levels_m"], [8.,8.78]) or np.allclose(run["levels_m"], [8.78,8.])
               for run in result["wall_runs"] if len(run["levels_m"])==2)
    np.testing.assert_array_equal(updated.vertices[n:], mesh.vertices[n:])
    np.testing.assert_array_equal(updated.faces, mesh.faces)
    mapped, result = fit_eave_levels(mesh, footprint, SteppedSurvey(), {"roof:shape":"gabled"})
    assert mapped is mesh and result["status"] == "mapped_roof_profile"


def test_lidar_roof_support_bypasses_spectral_inputs():
    class LidarSurvey(FlatSurvey):
        def roof_support(self, x, z):
            return np.ones(np.shape(x), dtype=bool)

        def color(self, x, z):
            raise AssertionError("Lidar-only fitting must not read photographic colors")

        def nir(self, x, z):
            raise AssertionError("Lidar-only fitting must not read near-infrared imagery")

    footprint = box(0, 0, 25, 25)
    mesh = build_building(footprint, {}, FlatSurvey(7))[0][0][1]
    fitted, receipt = fit_observed_roof(mesh, footprint, LidarSurvey(8))
    assert receipt["status"] == "fitted"
    assert fitted.bounds[1,1] > mesh.bounds[1,1]


def test_building_completed_after_the_survey_uses_mapped_height():
    survey = FlatSurvey(30)
    survey.provenance = {"surface_survey_end_year": 2021}
    pieces, receipt = build_building(box(0,0,25,25), {"start_date": "2024", "height": "12"}, survey)
    assert receipt["surface_predates_building"]
    assert receipt["roof_samples"] == 0
    assert pieces[0][1].bounds[1,1] == pytest.approx(12)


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
    with pytest.raises(ValueError, match="requires NPZ"):
        RoofGuides(tmp_path, source, survey, [5, 2, 3], allow_glb=False)

    from worldblox.roof_fit import store_guide_arrays

    p.unlink()
    receipt = tmp_path / "run.json"
    record = json.loads(receipt.read_text())
    record["model_format"] = "npz"
    record["features"]["w1"]["sha256"] = store_guide_arrays(tmp_path / "models" / "w1.npz", mesh)
    receipt.write_text(json.dumps(record))
    native = RoofGuides(tmp_path, source, survey, [5, 2, 3], allow_glb=False).get("w1")
    np.testing.assert_array_equal(native.faces, mesh.faces)
    np.testing.assert_array_equal(native.vertices, mesh.vertices.astype("<f4").astype(float) + [5, 2, 3])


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
