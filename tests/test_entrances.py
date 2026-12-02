import numpy as np
import trimesh
from shapely.geometry import Polygon, box

from worldblox.entrances import entrance_grades, index_entrances, render_entrances
from worldblox.grid import Grid


def test_source_topology_courtyard_levels_and_clip():
    outer = [(0, 0), (10, 0), (20, 0), (20, 10), (0, 10)]
    inner = [(8, 3), (10, 3), (12, 3), (12, 7), (8, 7)]
    poly = Polygon(outer, [inner])
    coordinates = {
        1: (10, 0),
        2: (10, 3),
        3: (16, 0),
        4: (5, 0),
        5: (7, 0),
        6: (0, 0),
        7: (8.5, 0),
        8: (2, 0),
        9: (15, 0),
    }
    varied = {
        2: {"door": "double", "width": "1.6 m"},
        3: {"level": "1"},
        4: {"barrier": "gate"},
        5: {"door": "no"},
        9: {"width": "multiple"},
    }
    nodes = [
        {"id": n, "tags": {"entrance": "yes", "door": "hinged", **varied.get(n, {})}}
        for n in coordinates
    ]
    relation = {
        "id": 1,
        "members": [
            {"type": "way", "ref": 10, "role": "outer"},
            {"type": "way", "ref": 11, "role": "inner"},
        ],
    }
    doors, counts = index_entrances(
        nodes,
        coordinates,
        [("r1.0", poly, {})],
        {10: {"nodes": [1, 3, 4, 5, 6, 7, 9]}, 11: {"nodes": [2]}},
        [relation],
        box(0, -1, 21, 11),
    )
    # Node 8 is nearby but not on any source perimeter way. Node 6 is ambiguous at a corner.
    assert counts["mapped"] == 9 and counts["incident_to_resolved_footprints"] == 8
    assert [d.node for d in doors["r1.0"]] == [1, 2, 7]
    by_node = {d.node: d for d in doors["r1.0"]}
    np.testing.assert_allclose(by_node[1].normal, [0, -1])
    np.testing.assert_allclose(by_node[2].normal, [0, 1])
    assert by_node[2].tagged_width and by_node[2].width == 1.6
    # Clip the intended strip: never generate the outward frame beyond the grid.
    clipped, _ = index_entrances(
        nodes,
        coordinates,
        [("r1.0", poly, {})],
        {10: {"nodes": [1]}, 11: {"nodes": [2]}},
        [relation],
        box(0, 0, 21, 11),
    )
    assert [d.node for d in clipped["r1.0"]] == [2]


def test_adjacent_buildings_share_no_external_entrance():
    segments = [{"id": 1, "tags": {"entrance": "yes", "door": "yes"}}]
    polys = [("w10", box(0, 0, 10, 10), {}), ("w11", box(10, 0, 20, 10), {})]
    doors, counts = index_entrances(
        segments,
        {1: (10, 5)},
        polys,
        {10: {"nodes": [1]}, 11: {"nodes": [1]}},
        [],
        box(-1, -1, 21, 11),
    )
    assert not doors and counts["incident_to_resolved_footprints"] == 1


def test_elevated_building_or_entrance_does_not_create_a_door_at_grade():
    position = {1: (5, 0)}
    for node_tags, wall_tags in [
        ({}, {"bridge": "yes"}),
        ({}, {"layer": "1"}),
        ({"layer": "1"}, {}),
    ]:
        nodes = [{"id": 1, "tags": {"entrance": "yes", "door": "hinged", **node_tags}}]
        result, stats = index_entrances(
            nodes,
            position,
            [("w1", box(0, 0, 10, 10), wall_tags)],
            {1: {"nodes": [1]}},
            [],
            box(-1, -1, 11, 11),
        )
        assert not result and stats["eligible_for_grade_placement"] == 0


def test_coincident_nodes_and_untyped_entrance_do_not_render():
    nodes = [
        {"id": 1, "tags": {"entrance": "yes", "door": "hinged"}},
        {"id": 2, "tags": {"entrance": "yes", "door": "double"}},
        {"id": 3, "tags": {"entrance": "main"}},
    ]
    doors, counts = index_entrances(
        nodes,
        {1: (2, 0), 2: (2, 0), 3: (5, 0)},
        [("w1", box(0, 0, 10, 10), {})],
        {1: {"nodes": [1, 2, 3]}},
        [],
        box(-2, -2, 12, 12),
    )
    assert counts["incident_to_resolved_footprints"] == 3
    assert counts["eligible_for_grade_placement"] == 0
    assert not any(doors.values())


def test_entrance_export_has_physical_relief_and_local_grade(tmp_path):
    footprint = box(0, 0, 10, 10)
    nodes = [{"id": 1, "tags": {"entrance": "main", "door": "double", "width": "1.8"}}]
    doors, _ = index_entrances(
        nodes,
        {1: (5, 0)},
        [("w1", footprint, {})],
        {1: {"nodes": [1]}},
        [],
        box(-1, -1, 11, 11),
    )
    shell = trimesh.creation.box([10, 12, 10])
    shell.apply_translation([5, 6, 5])

    # The original calibrated/cached survey may have sub-grid bumps that are absent
    # from the exported triangular terrain. Use the lattice under the doorway.
    class Survey:
        def ground(self, x, z):
            bump = np.where(np.isclose(x, 5.0), 2.0, 0.0)
            return 4 + x * 0.1 + bump

    grid = Grid((0, 0, 0.00019, 0.00019), tile_size=4.6)
    # This synthetic doorway faces south, into the grid rather than outside it.
    doors["w1"][0].normal[1] = 1
    grades = entrance_grades(grid, Survey(), doors)
    np.testing.assert_allclose(grades[1], 4.5)
    doors["w1"][0].normal[1] = -1
    detail, obs = render_entrances(doors["w1"], footprint, grades, shell)
    assert obs[0]["osm_node"] == 1 and obs[0]["threshold_elevation_m"] == 4.5
    assert obs[0]["width_source"] == "OSM" and obs[0]["height_source"] == "estimated"
    filename = tmp_path / "door.glb"
    detail.export(filename)
    saved = trimesh.load(filename, force="mesh", process=False)
    components = saved.split()
    assert len(components) == 5 and all(m.is_volume for m in components)
    assert saved.bounds[0, 1] == 4.5 and np.isclose(saved.bounds[0, 2], -0.16)
    # From the side, the two leaf faces sit 0.10 m behind the outer jamb/lintel faces.
    front_depths = sorted(round(-p.bounds[0, 2], 3) for p in components)
    assert front_depths == [0.06, 0.06, 0.16, 0.16, 0.16]
    shell.apply_translation([0, -7, 0])
    assert render_entrances(doors["w1"], footprint, grades, shell) == (None, [])


def test_trial_entrance_requires_both_path_endpoint_and_exposed_wall():
    from worldblox.entrances import recess_access_points

    poly = box(0, 0, 10, 10)
    args = ([{"id": 7, "tags": {"entrance": "main"}}], {7: (5, 0)},
            [("w1", poly, {})], {1: {"nodes": [7]}, 2: {"nodes": [8, 7],
             "tags": {"highway": "footway"}}}, [], box(-2, -2, 12, 12))
    assert not index_entrances(*args)[0]
    entries, _ = index_entrances(*args, path_entries=True)
    shell = trimesh.creation.box([10, 12, 10])
    shell.apply_translation([5, 6, 5])
    carved, records = recess_access_points(entries["w1"], poly, {7: .1}, shell)
    assert carved.is_volume and len(records) == 1
    from worldblox.appearance import _aerial_faces

    upward = carved.face_normals[:, 1] > 0.99
    roof = _aerial_faces(carved)
    assert np.any(upward & ~roof)
    np.testing.assert_allclose(carved.triangles_center[roof, 1], 12)
    np.testing.assert_allclose(carved.triangles_center[upward & ~roof, 1], .1)
    hit, _, _ = carved.ray.intersects_location([[5, 1, -1]], [[0, 0, 1]], multiple_hits=False)
    np.testing.assert_allclose(hit, [[5, 1, .16]], atol=.001)


def test_entrance_under_roof_requires_explicit_clear_height():
    from shapely.geometry import box
    wall = ("w1", box(0, 0, 10, 10), {"building": "yes"})
    for tags, expected in [
        ({"building": "roof", "min_height": "4"}, True),
        ({"building": "roof", "min_height": "2"}, False),
        ({"building": "roof", "layer": "1"}, False),
        ({"building": "yes", "min_height": "4"}, False),
    ]:
        entries, _ = index_entrances(
            [{"id": 1, "tags": {"entrance": "main", "door": "hinged"}}],
            {1: (5, 0)}, [wall, ("w2", box(3, -2, 7, 0), tags)],
            {1: {"nodes": [1]}, 2: {"nodes": []}}, [], box(-3, -3, 12, 12),
        )
        assert bool(entries.get("w1")) == expected


def test_overhead_clearance_uses_absolute_approach_elevation(monkeypatch):
    from types import SimpleNamespace
    from worldblox.entrances import check_overhead_grades

    roof = ("w2", box(0, 0, 3, 3), {"building": "roof", "min_height": "4"})
    monkeypatch.setattr("worldblox.entrances.prepare_building", lambda *args: SimpleNamespace(bottom=104.0))
    entries = {"w1": [SimpleNamespace(node=i, height=2.1, overhead_roofs=("w2",)) for i in (7, 8)]}
    grades = {7: 100.0, 8: 102.0}
    check_overhead_grades(entries, grades, [roof], SimpleNamespace(polygon=roof[1]), None)
    assert grades[7] == 100 and np.isnan(grades[8])


def test_sill_uses_fitted_tread_only_when_it_supports_the_width(monkeypatch):
    from types import SimpleNamespace
    from shapely import STRtree
    from shapely.geometry import LineString
    from worldblox import mapdata

    line = LineString([(0, 0), (0, 4)])
    shape = line.buffer(1, cap_style="flat")
    steps = mapdata.Feature("w1", "steps", "concrete", shape, {"step_count": "4"}, line)
    door = SimpleNamespace(node=1, origin=np.array([0., 0.]), normal=np.array([0., 1.]),
                           axis=np.array([1., 0.]), width=1.)
    scene = mapdata.Scenery([steps], STRtree([shape]), shape, {"hall": [door]})
    survey = SimpleNamespace(ground=lambda x, z: 10.)
    for tread_width, expected in [(2., 11.), (.45, 10.+mapdata.PAVEMENT_OFFSET_M)]:
        slab = trimesh.creation.box([tread_width, .2, 1.])
        slab.apply_translation([0, 10.9, .5])
        monkeypatch.setattr(mapdata, "_stairs", lambda *args: [slab])
        grades = {1: 9.}
        assert mapdata.door_approaches(scene, grades, survey) == {1: "w1"}
        assert np.isclose(grades[1], expected)
