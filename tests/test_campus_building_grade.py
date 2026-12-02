from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from worldblox.campus_building_grade import (
    feature_nodes,
    footprint_grade,
    independent_roof_grade,
)


def block(x0, z0, x1, z1, height=10):
    body = trimesh.creation.box(extents=(x1 - x0, height, z1 - z0))
    body.apply_translation(((x0 + x1) / 2, height / 2, (z0 + z1) / 2))
    return body


def test_footprint_includes_courtyard_and_measures_actual_scale_displacement():
    pieces = [
        block(0, 0, 12, 3),
        block(0, 9, 12, 12),
        block(0, 3, 3, 9),
        block(9, 3, 12, 9),
    ]
    mesh = trimesh.util.concatenate(pieces)
    source = box(0, 0, 12, 12).difference(box(3, 3, 9, 9))
    grade = footprint_grade(mesh, source)
    assert grade["mesh_silhouette_area_m2"] == 108
    assert grade["intersection_over_union"] == 1
    assert grade["mesh_east_south_span_m"] == [12, 12]
    mesh.apply_translation((2, 4, 0))
    displaced = footprint_grade(mesh, source)
    assert 0 < displaced["intersection_over_union"] < 1
    assert displaced["centroid_offset_m"] == pytest.approx(2)


class Survey:
    def __init__(self, ground_pair=True, old_roof=12.3):
        self.ground_pair = ground_pair
        self.old_roof = old_roof

    def reference_ground(self, x, z):
        return np.full_like(x, 0.3 if self.ground_pair else np.nan)

    def observed_ground(self, x, z):
        return np.zeros_like(x)

    ground = observed_ground

    def reference_surface(self, x, z):
        return np.full_like(x, self.old_roof)


def test_independent_elevations_use_local_ground_and_report_missing_mesh_coverage():
    mesh = block(0, 0, 15, 20, height=10)
    result = independent_roof_grade(mesh, box(0, 0, 20, 20), Survey())
    assert result["status"] == "measured"
    assert result["earlier_elevated_return_sites"] == 64
    assert result["mesh_hits"] == 48
    assert result["hit_fraction"] == 0.75
    assert result["median_signed_mesh_minus_reference_m"] == pytest.approx(-2)
    assert result["p90_absolute_m"] == pytest.approx(2)
    assert result["older_minus_primary_ground_m"] == pytest.approx(0.3)


def test_sparse_or_absent_reference_is_never_scored_as_measured():
    source = box(0, 0, 5, 5)
    mesh = block(0, 0, 5, 5)
    assert independent_roof_grade(mesh, source, Survey())["status"] == "sparse"
    assert (
        independent_roof_grade(mesh, source, Survey(False))["status"]
        == "ungraded_insufficient_paired_ground"
    )
    assert (
        independent_roof_grade(mesh, source, Survey(old_roof=np.nan))["status"]
        == "ungraded_no_independent_roof_returns"
    )


def test_screened_grade_separates_spectral_canopy_and_keeps_broad_result():
    class GreenCanopy(Survey):
        def reference_surface(self, x, z):
            return np.where(x > 10, 30.3, 10.3)

        def nir(self, x, z):
            return np.where(x > 10, 200.0, 40.0)

        def color(self, x, z):
            return np.full((len(x), 3), 40)

    result = independent_roof_grade(
        block(0, 0, 20, 20), box(0, 0, 20, 20), GreenCanopy()
    )
    assert result["p90_absolute_m"] == pytest.approx(20.0)
    assert result["screened"]["reference_sites"] == 32
    assert result["screened"]["p90_absolute_m"] == pytest.approx(0.0)


def test_tiny_footprint_uses_actual_native_cell_center_for_sparse_diagnostic():
    source = box(0.05, 0.05, 0.85, 0.85)
    result = independent_roof_grade(block(0, 0, 1, 1), source, Survey())
    assert result["status"] == "sparse"
    assert result["lattice_spacing_m"] == 1.0
    assert result["mesh_hits"] == 1
    assert result["screened"]["status"] == "ungraded_no_near_infrared_evidence"


def test_manifest_ownership_replacement_and_exact_id_boundaries():
    scene = SimpleNamespace(
        graph=SimpleNamespace(
            nodes_geometry=[
                "r01_c01_w1_0_0_0_building",
                "r01_c01_w1_1_0_0_building",
                "r01_c01_w1_1_0_0_0_building",
                "r01_c01_w11_0_0_0_building",
                "r01_c01_w11.2_0_0_0_building",
                "r01_c01_concrete",
                "replacement_roof",
            ]
        )
    )
    features = [
        {"id": k, "owner": "r01_c01"} for k in ("w1", "w1:1", "w11", "w11.2", "w9")
    ]
    receipt = {
        "feature_id": "w9",
        "removed_old_nodes": ["r01_c01_w9_0_0_0_building"],
        "inserted_nodes": ["replacement_roof"],
    }
    groups = feature_nodes(scene, features, receipt)
    assert set(groups) == {"w1", "w1:1", "w11", "w11.2", "w9"}
    assert len(groups["w1"]) == 2
    assert groups["w1:1"] == ["r01_c01_w1_1_0_0_0_building"]
    assert groups["w11"] == ["r01_c01_w11_0_0_0_building"]
    assert groups["w9"] == ["replacement_roof"]
    receipt["removed_old_nodes"] = ["r01_c01_w1_0_0_0_building"]
    with pytest.raises(ValueError, match="replacement"):
        feature_nodes(scene, features, receipt)
