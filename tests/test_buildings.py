from io import BytesIO

import numpy as np
from shapely.geometry import Polygon, box
import trimesh

from worldblox.buildings import DEFAULT_POLICY, LOCAL_PLANE_POLICY, build_building
from worldblox.experiment import evaluate_policy, mesh_heights, prepare_cases


class SlopedSurvey:
    def ground(self, x, z):
        return 89 + 0.003 * x

    def surface(self, x, z):
        return 112 + 0.1 * x + 0.25 * z


def test_courtyard_and_narrow_wing_survive_glb_export():
    poly = Polygon(
        [(0, 0), (65, 0), (65, 3), (35, 3), (35, 23), (0, 23)],
        holes=[[(5, 5), (15, 5), (15, 12), (5, 12)]],
    )
    [(name, mesh)], meta = build_building(poly, {}, SlopedSurvey(), LOCAL_PLANE_POLICY)
    restored = trimesh.load(
        BytesIO(mesh.export(file_type="glb")), file_type="glb", force="mesh"
    )
    assert name == "building" and meta["roof_samples"] > 100
    assert mesh.is_volume and restored.is_volume
    height = mesh_heights(restored, np.array([[7, 7], [60, 1], [22, 15], [62, 12]]))
    assert np.isnan(height[[0, 3]]).all()
    np.testing.assert_allclose(height[[1, 2]], [118.25, 117.95], atol=0.35)


def test_no_returns_use_tagged_feet_height_and_preserve_air_below_part():
    class NoRoof(SlopedSurvey):
        def surface(self, x, z):
            return np.full(len(x), np.nan)

    [(name, m)], meta = build_building(
        box(0, 0, 12, 8), {"height": "30 ft", "min_height": "2 m"}, NoRoof()
    )
    assert meta["roof_method"] == "tag or height prior"
    assert 91 <= m.bounds[0, 1] < 91.2
    assert 98.1 <= m.bounds[1, 1] < 98.3


def test_split_and_grader_use_disjoint_buildings_and_fixed_triangles():
    features = [(str(i), box(i * 20, 2, i * 20 + 15, 14), {}) for i in range(20)]
    dev, locked = prepare_cases(features, SlopedSurvey())
    assert {c.feature_id for c in dev}.isdisjoint({c.feature_id for c in locked})
    for case in dev:
        points = {tuple(p) for p in case.building.samples.xy[case.train_mask]}
        assert all(tuple(p) not in points for p in case.targets_xy)
    baseline = evaluate_policy(dev, DEFAULT_POLICY)
    local = evaluate_policy(dev, LOCAL_PLANE_POLICY)
    assert baseline["coverage"] == 1 and baseline["triangles"] == local["triangles"]
    assert local["median_abs_m"] < 0.2


def test_floor_count_includes_skipped_levels_beneath_a_building_part():
    class LevelSurvey:
        def surface(self, x, z):
            return np.full_like(x, np.nan)

        def ground(self, x, z):
            return np.full_like(x, 60.0)

    tags = {"building:levels": "5", "building:min_level": "2", "roof:height": "1 m"}
    [(_, mesh)], _ = build_building(box(0, 0, 12, 8), tags, LevelSurvey())
    np.testing.assert_allclose(mesh.bounds[:, 1], [66.4, 77.0])
