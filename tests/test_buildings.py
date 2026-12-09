from io import BytesIO

import numpy as np
from shapely.geometry import Point, Polygon, box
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


def test_courtyards_touching_at_one_corner_have_distinct_walls():
    # The first courtyard touches the exterior and the second touches the first.
    poly = Polygon(box(0, 0, 25, 20).exterior, holes=[
        [(0, 10), (4, 7), (8, 10), (4, 13)],
        [(8, 10), (12, 7), (16, 10), (12, 13)],
    ])
    [(_, mesh)], _ = build_building(poly, {}, SlopedSurvey())
    mesh.vertices = mesh.vertices.astype(np.float32)
    mesh.merge_vertices()
    assert mesh.is_volume and mesh.nondegenerate_faces().all()
    assert np.isnan(mesh_heights(mesh, np.array([[4., 10.], [12., 10.]]))).all()
    floor_area = mesh.area_faces[mesh.face_normals[:, 1] < -.99].sum()
    assert abs(floor_area - poly.area) < .0001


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


def test_mapped_gable_ridge_orientation_in_exported_roof():
    class NoRoof:
        def ground(self, x, z):
            return np.zeros_like(x)

        def surface(self, x, z):
            return np.full_like(x, np.nan)

    # Halfway from the ridge to an eave on either axis of a rectangular footprint.
    probes = np.array([[6, 4], [12, 2]])
    for orientation, expected in [("along", [10, 8]), ("across", [8, 10])]:
        tags = {
            "roof:shape": "gabled",
            "roof:orientation": orientation,
            "roof:height": "4",
            "height": "10",
        }
        [(_, mesh)], _ = build_building(box(0, 0, 24, 8), tags, NoRoof())
        saved = trimesh.load(
            BytesIO(mesh.export(file_type="glb")), file_type="glb", force="mesh"
        )
        assert saved.is_volume
        np.testing.assert_allclose(mesh_heights(saved, probes), expected, atol=0.01)


def test_mapped_roof_storey_and_measured_height_precedence():
    class NoRoof:
        def ground(self, x, z):
            return np.zeros_like(x)

        def surface(self, x, z):
            return np.full_like(x, np.nan)

    tags = {"building:levels": "2", "roof:levels": "1", "roof:shape": "gabled"}
    for override, expected in [
        ({}, [9.6, 6.4]),
        ({"height": "13"}, [13.0, 9.8]),
        ({"roof:height": "2"}, [8.4, 6.4]),
        ({"roof:levels": "invalid"}, [6.4, 4.736]),
    ]:
        [(_, mesh)], _ = build_building(box(0, 0, 24, 8), tags | override, NoRoof())
        np.testing.assert_allclose(mesh_heights(mesh, np.array([[12, 4], [12, 0]])), expected)


def test_dome_cap_preserves_mapped_eave_and_explicit_total_height():
    class NoRoof:
        def ground(self, x, z):
            return np.zeros_like(x)

        def surface(self, x, z):
            return np.full_like(x, np.nan)

    poly = Point(0, 0).buffer(4, quad_segs=6)
    tags = {"roof:shape": "dome", "building:levels": "3", "roof:height": "3"}
    for overrides, eave in [({}, 9.6), ({"height": "20"}, 17.0)]:
        [(_, mesh)], _ = build_building(poly, tags | overrides, NoRoof())
        assert mesh.is_volume
        probes = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
        np.testing.assert_allclose(
            mesh_heights(mesh, probes),
            [eave + 3, eave + 3 * np.sqrt(0.75), eave],
            atol=0.02,
        )
    [(_, clipped)], meta = build_building(
        poly, tags, NoRoof(), complete_footprint=False
    )
    assert "roof_profile" not in meta
    assert np.ptp(mesh_heights(clipped, probes)) < 1e-7


def test_open_shelter_keeps_roof_and_uses_grounded_posts_only_for_supported_tags():
    from worldblox.buildings import open_pillar_shelter

    footprint = box(0, 0, 6, 7)
    tags = {"building": "roof", "amenity": "shelter"}
    survey = SlopedSurvey()
    pieces, _ = build_building(footprint, tags, survey)
    shell = pieces[0][1]
    # Supply a level roof so the test is independent of roof surveying policy.
    half = len(shell.vertices) // 2
    shell.vertices[:half, 1] = 93.0
    roof, posts = open_pillar_shelter(footprint, tags, survey, shell)
    assert np.allclose(roof.vertices[:half], shell.vertices[:half])
    assert np.isclose(roof.bounds[1, 1] - roof.bounds[0, 1], 0.25)
    assert len(posts.split()) == 4
    assert np.isclose(posts.bounds[1, 1], roof.bounds[0, 1])
    assert open_pillar_shelter(footprint, dict(tags, location="roof"), survey, shell) is None
    assert open_pillar_shelter(footprint, {"building": "yes"}, survey, shell) is None


def test_export_keeps_wall_color_at_shared_roof_edge(tmp_path):
    from worldblox.export import add_local, linear_colors, store_glb

    [(name, shell)], _ = build_building(box(0, 0, 12, 10),
                                       {"building:material": "concrete", "roof:colour": "#102030"},
                                       SlopedSurvey())
    original = shell.triangles.copy()
    local, assembly = trimesh.Scene(), trimesh.Scene()
    add_local(local, assembly, shell, "r00_c00_test_" + name, np.zeros(3), np.zeros(3))
    for label, scene in (("tile", local), ("assembled", assembly)):
        path = tmp_path / (label + ".glb")
        store_glb(scene, path)
        loaded = trimesh.load_scene(path, process=False)
        mesh, = loaded.geometry.values()
        np.testing.assert_allclose(mesh.triangles, original, atol=1e-5)
        colors = mesh.visual.vertex_colors[mesh.faces]
        roof = mesh.face_normals[:, 1] > .01
        assert roof.any() and (~roof).any()
        assert (colors[roof] == linear_colors([[16, 32, 48, 255]])[0]).all()
        assert (colors[~roof] == linear_colors([[183, 181, 171, 255]])[0]).all()


def test_limestone_tag_uses_stone_wall_palette():
    meshes = []
    for material in ("limestone", "stone"):
        [(name, mesh)], _ = build_building(box(0, 0, 12, 10),
                                          {"building:material": material}, SlopedSurvey())
        meshes.append(mesh.visual.face_colors[abs(mesh.face_normals[:, 1]) < .01])
    np.testing.assert_array_equal(meshes[0], meshes[1])
    assert (meshes[0] == [180, 170, 149, 255]).all()
