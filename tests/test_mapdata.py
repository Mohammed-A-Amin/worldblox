import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from worldblox.grid import Grid
from worldblox.mapdata import (
    Feature,
    Scenery,
    _buildings_without_overdraw,
    _draped,
    _relation_polygon,
    build_scenery,
    load_map,
)


class Plane:
    def ground(self, x, z):
        return 30 + 0.05 * np.asarray(x) + 0.02 * np.asarray(z)

    def surface(self, x, z):
        return self.ground(x, z) + 8


def test_split_multipolygon_preserves_courtyard_and_island():
    lines = {
        1: LineString([(0, 0), (20, 0), (20, 20)]),
        2: LineString([(0, 0), (0, 20), (20, 20)]),
        3: box(5, 5, 15, 15).exterior,
        4: box(8, 8, 12, 12).exterior,
    }
    rel = {
        "members": [
            {"type": "way", "ref": i, "role": r}
            for i, r in [(1, "outer"), (2, "outer"), (3, "inner"), (4, "outer")]
        ]
    }
    assert _relation_polygon(rel, lines).area == 316


def test_parent_only_fills_area_outside_building_parts():
    parent = (
        "w10",
        box(0, 0, 12, 10),
        {"building": "university", "name": "Building A"},
    )
    child = ("w11", box(3, 0, 9, 10), {"building:part": "yes", "height": "30"})
    parents = {}
    out = _buildings_without_overdraw([parent, child], parents)
    assert parents == {"w11": parent[0], parent[0] + ".0": parent[0], parent[0] + ".1": parent[0]}
    assert sum(p.area for _, p, _ in out) == parent[1].area
    assert len(out) == 3
    assert out[-1][2]["name"] == "Building A"
    assert [row[0] for row in out] == [
        row[0] for row in _buildings_without_overdraw([child, parent])
    ]


def test_draped_surface_is_watertight_preserves_holes_and_follows_slope():
    mesh = _draped(
        Polygon(box(2, 2, 32, 32).exterior, [box(8, 8, 13, 14).exterior]), Plane(), 0.2
    )
    assert mesh.is_watertight and mesh.volume > 0
    top = mesh.triangles_center[mesh.face_normals[:, 1] > 0.8]
    assert not np.any(shapely.contains_xy(box(8, 8, 13, 14), top[:, 0], top[:, 2]))
    np.testing.assert_allclose(top[:, 1], Plane().ground(top[:, 0], top[:, 2]) + 0.2)


def test_load_feature_tags_clip_tree_and_keep_exposed_surface(monkeypatch, tmp_path):
    grid = Grid()
    coords = [(4, 5), (44, 5), (44, 35), (4, 35), (0.1, 40), (62, 50)]
    nodes = []
    for i, (x, z) in enumerate(coords, 1):
        lon, lat = grid.lonlat(x, z)
        nodes.append({"id": i, "type": "node", "lon": lon, "lat": lat})
    nodes[4]["tags"] = {"natural": "tree"}
    ways = [
        {
            "id": 11,
            "type": "way",
            "nodes": [1, 2, 3, 4, 1],
            "tags": {"building": "yes"},
        },
        {"id": 12, "type": "way", "nodes": [5, 6], "tags": {"waterway": "stream"}},
        {
            "id": 13,
            "type": "way",
            "nodes": [1, 2],
            "tags": {"waterway": "stream", "tunnel": "culvert"},
        },
    ]
    monkeypatch.setattr(
        "worldblox.mapdata._map_boxes", lambda *args: iter(nodes + ways)
    )
    buildings, scene, report = load_map(grid, tmp_path)
    assert len(buildings) == 1
    assert report["scenery_counts"] == {"tree": 1, "waterway": 1}
    meshes = dict(build_scenery(scene, next(grid.tiles()).polygon, Plane()))
    assert set(meshes) == {"bark", "foliage", "water"}
    for mesh in meshes.values():
        assert mesh.is_watertight
        assert mesh.bounds[0, 0] >= 0


def test_grove_peaks_preserve_one_inferred_tree_across_tile_boundary():
    from worldblox.mapdata import Feature, Scenery, _grove_trees

    bounds = box(0, 0, 64, 40)
    grove = Feature("w4", "grove", "grass", bounds, {})
    scene = Scenery([grove], shapely.STRtree([bounds]), bounds)

    class Canopy(Plane):
        def surface(self, x, z):
            return self.ground(x, z) + 17 * np.exp(
                -((x - 32) ** 2 + (z - 20) ** 2) / 35
            )

    for tile in [box(0, 0, 32, 40), box(32, 0, 64, 40), bounds]:
        peaks = list(_grove_trees(scene, tile, Canopy()))
        assert len(peaks) == 1
        assert tuple(peaks[0].geometry.coords[0]) == (32, 20)
        np.testing.assert_allclose(peaks[0].tags["height"], 17)


def test_dateline_request_splits_and_joins_crossing_features(monkeypatch, tmp_path):
    grid = Grid((179.9994, 10.0, -179.9994, 10.001))
    corners = [
        (179.99965, 10.0002),
        (-179.99965, 10.0002),
        (-179.99965, 10.0008),
        (179.99965, 10.0008),
    ]
    nodes = [
        {"id": i, "type": "node", "lon": x, "lat": y}
        for i, (x, y) in enumerate(corners, 1)
    ]
    way = {
        "id": 42,
        "type": "way",
        "nodes": [1, 2, 3, 4, 1],
        "tags": {"building": "yes"},
    }
    boxes = []

    def fetch(bounds, *args):
        boxes.append(bounds)
        return [*nodes, way]

    monkeypatch.setattr("worldblox.mapdata._map_boxes", fetch)
    buildings, _, _ = load_map(grid, tmp_path)
    assert len(boxes) == 2
    assert boxes[0][2] == 180 and boxes[1][0] == -180
    assert all(0 < e - w < 0.01 for w, _, e, _ in boxes)
    assert len(buildings) == 1 and buildings[0][0] == "w42"
    assert grid.polygon.contains(buildings[0][1])
    assert 4500 < buildings[0][1].area < 5500


def test_mapped_wall_follows_grade_preserves_gate_and_meets_at_tile_edge(
    monkeypatch, tmp_path
):
    grid = Grid()
    nodes = []
    for i, x in enumerate((125, 134, 155), 1):
        lon, lat = grid.lonlat(x, 20)
        nodes.append({"type": "node", "id": i, "lon": lon, "lat": lat})
    nodes[1]["tags"] = {"barrier": "gate", "width": "3"}
    tags = {"barrier": "wall", "material": "concrete", "height": "1.4", "width": "0.4"}
    wall = {"type": "way", "id": 10, "nodes": [1, 2, 3], "tags": tags}
    monkeypatch.setattr(
        "worldblox.mapdata._map_boxes", lambda *args: iter([*nodes, wall])
    )
    _, scene, _ = load_map(grid, tmp_path)
    assert len(scene.features) == 1
    assert scene.features[0].kind == "wall"
    footprint = scene.features[0].geometry
    assert not footprint.intersects(box(132.6, 19, 135.4, 21))
    np.testing.assert_allclose(footprint.bounds, [125, 19.8, 155, 20.2], atol=1e-4)

    meshes = [
        dict(build_scenery(scene, tile.polygon, Plane()))["concrete"]
        for tile in list(grid.tiles())[:2]
    ]
    for mesh in meshes:
        assert mesh.is_watertight and mesh.volume > 0
        top = mesh.triangles_center[mesh.face_normals[:, 1] > 0.8]
        np.testing.assert_allclose(
            top[:, 1], Plane().ground(top[:, 0], top[:, 2]) + 1.4
        )
    edge = grid.tile_size
    np.testing.assert_allclose(meshes[0].bounds[1, 0], edge)
    np.testing.assert_allclose(meshes[1].bounds[0, 0], edge)
    seam_vertices = [
        sorted(mesh.vertices[np.isclose(mesh.vertices[:, 0], edge), 1].round(5))
        for mesh in meshes
    ]
    assert seam_vertices[0] == seam_vertices[1]


def test_double_crossing_bars_split_at_center_and_preserve_tile_phase():
    from worldblox.mapdata import Feature, Scenery, _crossing_paint

    road = Feature("road", "road", "asphalt", box(2, -4, 9, 4), {"highway": "residential"})
    line = LineString([(0, 0), (12, 0)])
    crossing = Feature("cross", "road", "concrete", line.buffer(1, cap_style="flat"),
                       {"footway": "crossing", "crossing:markings": "zebra:double"}, line)
    region = box(-1, -5, 15, 5)
    scene = Scenery([road, crossing], shapely.STRtree([road.geometry, crossing.geometry]), region)
    paint, _ = _crossing_paint(crossing, scene, region)
    assert road.geometry.covers(paint)
    assert paint.contains(shapely.Point(4.5, .6))
    assert not paint.contains(shapely.Point(4.5, 0))
    halves = [_crossing_paint(crossing, scene, tile)[0] for tile in
              (box(-1,-5,4.5,5), box(4.5,-5,15,5))]
    assert paint.symmetric_difference(shapely.union_all(halves)).area < 1e-8
    crossing.tags["crossing:markings"] = "yes"
    assert _crossing_paint(crossing, scene, region) is None


def test_split_path_has_same_pavement_as_unsplit_bend(monkeypatch, tmp_path):
    grid = Grid()
    nodes = []
    for i, (x, z) in enumerate([(5, 15), (15, 15), (15, 25), (25, 15), (10, 5)], 1):
        lon, lat = grid.lonlat(x, z)
        nodes.append({"id": i, "type": "node", "lon": lon, "lat": lat})

    def pavement(refs, layers):
        ways = [
            {"id": i, "type": "way", "nodes": r, "tags": {"highway": "footway", "width": "2", "layer": layer}}
            for i, (r, layer) in enumerate(zip(refs, layers), 10)
        ]
        monkeypatch.setattr("worldblox.mapdata._map_boxes", lambda *args: iter(nodes + ways))
        _, scene, sources = load_map(grid, tmp_path)
        return shapely.union_all([f.geometry for f in scene.features]), sources

    whole, _ = pavement([[1, 2, 3]], ["0"])
    split, info = pavement([[2, 1], [2, 3]], ["0", "0"])
    assert split.symmetric_difference(whole).area < 1e-6
    assert 0.7 < info["path_bends_added_area_m2_by_node"]["2"] < 0.8
    separated, info = pavement([[2, 1], [2, 3]], ["0", "1"])
    assert not info["path_bends_added_area_m2_by_node"]
    assert whole.difference(separated).area > 0.7
    _, branched = pavement([[1, 2], [2, 3], [4, 2, 5]], ["0", "0", "0"])
    assert not branched["path_bends_added_area_m2_by_node"]


def test_sidewalk_with_two_snapped_curb_joins_keeps_both_paved_bends():
    from worldblox.mapdata import Feature, _join_split_paths

    # Mapped SF sidewalk with a near-collinear crossing at its first curb.
    sidewalk = LineString([(6.89534834, 3.81185668), (5.77645684, 4.02274185),
                           (4.69280603, 5.99840299), (4.81614840, 7.48569845)])
    crossings = [LineString([sidewalk.coords[0], (13.28272103, 2.61314093)]),
                 LineString([sidewalk.coords[-1], (5.82050769, 12.86882007)])]

    def pavement(line, role, material):
        shape = line.buffer(.85, cap_style="flat", join_style="round", quad_segs=3)
        return Feature(role, "road", material, shape, {}), (1.7, material, "footway", "0", "0", role)

    side = pavement(sidewalk, "sidewalk", "concrete")
    ends = {}
    for i, (crossing, edge) in enumerate(zip(crossings, (sidewalk.coords[:2], sidewalk.coords[-2:][::-1]))):
        ends[i] = [(*pavement(crossing, "crossing", "asphalt"), crossing.coords[:2]), (*side, edge)]
    repaired = _join_split_paths(ends, {("node", i): {"tags": {"kerb": "lowered"}} for i in ends})
    assert set(repaired) == {"0", "1"} and min(repaired.values()) > 0
    assert side[0].geometry.geom_type == "Polygon" and side[0].geometry.is_valid
    assert side[0].geometry.covers(sidewalk)


def test_only_attached_roof_over_ground_route_receives_estimated_underside():
    from worldblox.mapdata import Feature, Scenery, attached_path_canopies

    roof = box(0, 0, 5, 6)
    wall = ("building", box(-4, 0, 0, 6), {"building": "yes"})
    line = LineString([(3, -2), (3, 8)])
    road = Feature("path", "road", "pavers", line.buffer(1), {"highway":"footway"}, line)
    scene = Scenery([road], shapely.STRtree([road.geometry]), box(-10, -10, 10, 10))

    def selected(tags, walls):
        return attached_path_canopies([("roof", roof, {"building":"roof"} | tags), *walls], scene)

    assert selected({}, [wall])["roof"]["pedestrian_ways"] == ["path"]
    assert not selected({}, [])
    assert not selected({"min_height":"3.2"}, [wall])
    assert not selected({"location":"roof"}, [wall])
    road.tags["level"] = "1"
    assert not selected({}, [wall])


def test_handrail_sides_and_tile_clipping():
    from worldblox.mapdata import Feature, _handrail_sides, _stair_rails

    assert _handrail_sides({"handrail": "no"}) == ()
    assert _handrail_sides({"handrail": "yes", "handrail:right": "no"}) == ("left",)
    assert _handrail_sides({"handrail:center": "yes"}) == ("center",)
    line = LineString([(0, 4), (10, 4)])
    f = Feature(
        "flight",
        "steps",
        "concrete",
        line.buffer(1, cap_style="flat"),
        {"handrail:left": "yes", "step_count": "7"},
        line,
    )
    meshes = list(_stair_rails(f, box(0, 0, 5, 10), Plane()))
    assert meshes and all(m.is_volume for m in meshes)
    bounds = np.array([m.bounds for m in meshes])
    assert bounds[:, 1, 0].max() <= 5.000001
    assert 3.05 < bounds[:, 0, 2].min() < bounds[:, 1, 2].max() < 3.2


def test_bollard_is_one_closed_post_at_mapped_position():
    from shapely.geometry import Point
    from worldblox.mapdata import Feature, _prop

    node = Feature("n1","bollard","",Point(4,8),{"material":"wood","height":"1.2","width":"0.24"})
    [(mat,mesh)] = _prop(node,box(0,0,10,10),Plane())
    assert mat=="wood" and mesh.is_volume
    np.testing.assert_allclose(mesh.extents,[.24,1.2,.24])
    np.testing.assert_allclose(mesh.bounds[0,1],Plane().ground(4,8))


def test_linear_bench_preserves_way_span_and_seat_height_on_path():
    from worldblox.mapdata import Feature, Scenery, build_scenery
    from worldblox.experiment import mesh_heights

    line=LineString([(1,2),(8,2)])
    path=Feature("w1","road","concrete",line.buffer(1),{"highway":"footway"},line)
    bench=Feature("w2","bench_way","wood",line.buffer(.23,cap_style="flat"),{"material":"wood"},line)
    features=[path,bench]
    bounds=box(0,0,10,10)
    scenery=Scenery(features,shapely.STRtree([f.geometry for f in features]),bounds)
    meshes=dict(build_scenery(scenery,bounds,Plane()))
    xy=np.array([[2,2],[4,2],[7,2]])
    np.testing.assert_allclose(mesh_heights(meshes["wood"],xy)-mesh_heights(meshes["concrete"],xy),.46,atol=1e-4)
    np.testing.assert_allclose(meshes["wood"].bounds[:,0],[1,8])
    assert meshes["wood"].is_volume and meshes["metal"].is_volume


def test_fence_gate_stays_open_and_sloped_rails_clip_at_tile_edges(monkeypatch, tmp_path):
    grid = Grid()
    nodes = []
    for i, x in enumerate((125, 134, 155), 1):
        lon, lat = grid.lonlat(x, 20)
        nodes.append(dict(type="node", id=i, lon=lon, lat=lat))
    nodes[1]["tags"] = {"barrier": "gate", "width": "3"}
    tags = {"barrier": "fence", "fence_type": "railing", "material": "wood"}
    way = dict(type="way", id=10, nodes=[1, 2, 3], tags=tags)
    raised = dict(way, id=11, tags=tags | {"level:ref": "2"})
    monkeypatch.setattr("worldblox.mapdata._map_boxes", lambda *args: iter([*nodes, way, raised]))
    _, scene, _ = load_map(grid, tmp_path)
    assert sorted(f.id for f in scene.features) == ["w10:rail0", "w10:rail1"]
    west, east = [dict(build_scenery(scene, t.polygon, Plane()))["wood"]
                  for t in list(grid.tiles())[:2]]
    assert np.isclose(west.bounds[1, 0], grid.tile_size)
    assert np.isclose(east.bounds[0, 0], grid.tile_size)
    # Every rail triangle lies entirely on one side of the three-metre gate.
    x = west.triangles[:, :, 0]
    assert ((x.max(axis=1) <= 132.5) | (x.min(axis=1) >= 135.5)).all()


def test_bicycle_row_requires_a_plausible_capacity_and_narrow_footprint():
    from shapely.geometry import LineString
    from worldblox.mapdata import _bike_row

    narrow = LineString(box(0, 0, 10, 2).exterior.coords)
    wide = LineString(box(0, 0, 10, 5).exterior.coords)
    line = _bike_row(narrow, {"capacity": "20"})
    assert line.length == 10 and line.centroid.y == 1
    assert _bike_row(wide, {"capacity": "20"}) is None
    for capacity in ("", "unknown", "0", "100"):
        assert _bike_row(narrow, {"capacity": capacity}) is None


def test_draped_hole_touching_exterior_preserves_both_wall_sections():
    surface = Polygon(box(1, 1, 11, 11).exterior, [[(1, 5), (4, 4), (4, 6), (1, 5)]])
    mesh = _draped(surface, Plane(), 0.2)
    assert mesh.is_watertight and mesh.is_winding_consistent
    np.testing.assert_allclose(mesh.volume, surface.area * 0.18)


def test_draped_brick_keeps_closed_uv_seams_after_a_micron_edge_collapses():
    from worldblox.brick import finish

    z = 51.012694
    surface = Polygon([(125, z), (129.465210, z), (129.465210, z+.000001),
                       (130, 59), (125, 59)])
    mesh = finish(_draped(surface, Plane(), .2), (142, 77, 56), tile_origin=np.zeros(3))
    mesh.vertices = mesh.vertices.astype(np.float32)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    assert mesh.is_volume and mesh.nondegenerate_faces().all()
    np.testing.assert_allclose(mesh.volume, surface.area * .18, rtol=.0001)


def test_crossing_join_uses_sidewalk_material_at_lowered_curb(tmp_path, monkeypatch):
    grid = Grid()
    nodes = []
    for i, (x, z) in enumerate([(10, 20), (20, 20), (20, 30)], 1):
        lon, lat = grid.lonlat(x, z)
        nodes.append(dict(type="node", id=i, lon=lon, lat=lat))
    ways = [dict(type="way", id=i, nodes=refs, tags=dict(highway="footway", footway=role, surface=material))
            for i, refs, role, material in [(9, [1, 2], "crossing", "asphalt"), (10, [2, 3], "sidewalk", "concrete")]]
    monkeypatch.setattr("worldblox.mapdata._map_boxes", lambda *args: iter(nodes + ways))
    _, original, _ = load_map(grid, tmp_path)
    nodes[1]["tags"] = {"kerb": "lowered"}
    _, repaired, info = load_map(grid, tmp_path)
    before = {f.material: f.geometry for f in original.features}
    after = {f.material: f.geometry for f in repaired.features}
    assert info["path_bends_added_area_m2_by_node"]["2"] > 0.4
    assert after["asphalt"].equals(before["asphalt"])
    assert after["concrete"].area > before["concrete"].area + 0.4


def test_hedge_respects_gate_width_and_exported_ground(monkeypatch, tmp_path):
    from worldblox.experiment import mesh_heights
    from worldblox.terrain import ground_grid

    grid = Grid()
    tile = next(grid.tiles())
    elements = []
    for i, x in enumerate((8, 14, 20), 1):
        lon, lat = grid.lonlat(x, 12)
        elements.append(dict(id=i, type="node", lon=lon, lat=lat))
    elements[1]["tags"] = {"barrier": "gate", "width": "2"}
    elements.append(dict(id=10, type="way", nodes=[1, 2, 3],
                         tags={"barrier": "hedge", "height": "1.5", "width": "1"}))
    monkeypatch.setattr("worldblox.mapdata._map_boxes", lambda *args: iter(elements))
    _, scenery, _ = load_map(grid, tmp_path)
    _, _, ground = ground_grid(tile.polygon.bounds, Plane())
    mesh = dict(build_scenery(scenery, tile.polygon, Plane(), ground + 2))["foliage"]
    xy = np.array([[10, 12], [17, 12], [14, 12], [10, 12.6]])
    top = mesh_heights(mesh, xy)
    np.testing.assert_allclose(top[:2], Plane().ground(*xy[:2].T) + 3.5, atol=1e-5)
    assert np.isnan(top[2:]).all()
    assert mesh.is_watertight


def test_tagged_point_bench_has_attached_arm_and_back_supports():
    from shapely.geometry import Point
    from worldblox.mapdata import Feature, _prop

    def occupied(tags):
        bench = Feature("n1", "bench", "", Point(4, 8), tags)
        meshes = _prop(bench, box(0, 0, 10, 10), Plane(), support_height=0)
        # At 90 degrees the length of the bench runs along the Z axis.
        probes = np.array([[4 - .2, .535, 8 + .53], [4, .70, 8 - .68],
                           [4, .70, 8 + .68], [4, .70, 8]])
        return np.any([mesh.contains(probes) for _, mesh in meshes], axis=0)

    assert occupied({"direction": "90", "armrest": "yes", "backrest": "yes"}).tolist() == [True, True, True, False]
    assert not occupied({"direction": "90", "armrest": "no"}).any()


def test_rooftop_pool_uses_same_measured_waterline_across_tiles():
    from worldblox.mapdata import Feature, Scenery
    from worldblox.terrain_fit import raster_centers

    pool = box(1, 1, 20, 12)
    tags = {"leisure": "swimming_pool", "location": "roof"}
    scene = Scenery([Feature("pool", "area", "water", pool, tags)], shapely.STRtree([pool]), pool)

    class Measured(Plane):
        def __init__(self, rim):
            self.rim = rim

        def surface_observations(self, bounds):
            xy = raster_centers(bounds, 1, (.5, .5))
            return xy, np.where(shapely.contains_xy(pool, *xy.T), 42., self.rim)

    for tile in (box(0, 0, 10, 14), box(10, 0, 22, 14)):
        (_, mesh), = build_scenery(scene, tile, Measured(42.1))
        assert mesh.is_watertight
        np.testing.assert_allclose(mesh.triangles_center[mesh.face_normals[:, 1] > .99, 1], 42.)
        for survey in (Measured(46.), Plane()):
            (_, fallback), = build_scenery(scene, tile, survey)
            assert fallback.bounds[1, 1] < 33


def test_service_junction_preserves_grade_separations_and_unconnected_crossings():
    from worldblox.mapdata import Feature, Scenery, _service_junction_surface

    def road(name, coords, material, **tags):
        line = LineString(coords)
        return Feature(name, "road", material, line.buffer(2, cap_style="flat"), tags, line)

    driveway = road("drive", [(0, -10), (0, 0)], "concrete", highway="service")
    street = road("street", [(-8, 0), (0, 0), (8, 0)], "asphalt", highway="tertiary")
    scenery = Scenery([street], shapely.STRtree([street.geometry]), box(-10, -10, 10, 10))
    clip = box(-1, -8, 1, -1)
    assert _service_junction_surface(driveway, scenery, clip).area == 12
    for tags in ({"layer": "1"}, {"bridge": "yes"}, {"traffic_calming": "table"}):
        street.tags.update(tags)
        assert _service_junction_surface(driveway, scenery, clip).equals(clip)
        del street.tags[next(iter(tags))]
    street.centerline = LineString([(-8, 0), (8, 0)])
    assert _service_junction_surface(driveway, scenery, clip).equals(clip)


def test_inferred_footway_ends_at_shared_service_pavement():
    from worldblox.mapdata import Feature, Scenery, _footway_service_surface

    line = LineString([(0, 0), (5, 1)])
    path = Feature("path", "road", "concrete", line.buffer(1, cap_style="flat"), {"highway":"footway"}, line)
    drive = LineString([(0, 0), (5, 5)])
    road = Feature("drive", "road", "asphalt", drive.buffer(2, cap_style="flat"), {"highway":"service"}, drive)
    scene = Scenery([path, road], shapely.STRtree([path.geometry, road.geometry]), box(-5, -5, 8, 8))
    expected = path.geometry.difference(road.geometry)
    assert expected.area < path.geometry.area
    trimmed = _footway_service_surface(path, scene, path.geometry)
    assert trimmed.symmetric_difference(expected).area < 1e-12
    for tags in ({"surface":"concrete"}, {"footway":"crossing"}, {"bridge":"yes"}):
        path.tags.update(tags)
        assert _footway_service_surface(path, scene, path.geometry).equals(path.geometry)
        del path.tags[next(iter(tags))]


def test_inferred_footway_can_end_at_an_interior_service_road_vertex():
    from worldblox.mapdata import Feature, Scenery, _footway_service_surface

    path_line = LineString([(0, 0), (0, 6)])
    road_line = LineString([(-5, 0), (0, 0), (5, 0)])
    path = Feature(
        "path", "road", "concrete", path_line.buffer(1, cap_style="flat"),
        {"highway": "footway"}, path_line,
    )
    road = Feature(
        "road", "road", "asphalt", road_line.buffer(2, cap_style="flat"),
        {"highway": "service"}, road_line,
    )
    scenery = Scenery([path, road], shapely.STRtree([path.geometry, road.geometry]), box(-5, -5, 5, 8))
    expected = path.geometry.difference(road.geometry)
    assert expected.area < path.geometry.area
    assert _footway_service_surface(path, scenery, path.geometry).equals(expected)

    for protected_tags in ({"surface": "concrete"}, {"surface": "unpaved"}, {"footway": "crossing"}, {"layer": "1"}):
        path.tags = {"highway": "footway", **protected_tags}
        assert _footway_service_surface(path, scenery, path.geometry).equals(path.geometry)

    path.tags = {"highway": "footway", "surface": "paved"}
    assert _footway_service_surface(path, scenery, path.geometry).equals(expected)
    road.material = "gravel"
    assert _footway_service_surface(path, scenery, path.geometry).equals(path.geometry)
    road.material = "asphalt"
    road.tags["surface"] = "sand"
    assert _footway_service_surface(path, scenery, path.geometry).equals(path.geometry)

    path.tags = {"highway": "footway"}
    road.centerline = LineString([(-5, 0), (5, 0)])
    assert _footway_service_surface(path, scenery, path.geometry).equals(path.geometry)


def test_generic_paved_footway_can_join_explicit_asphalt_footway():
    from worldblox.mapdata import Feature, Scenery, _footway_service_surface

    path_line = LineString([(0, 0), (0, 6)])
    other_line = LineString([(0, 0), (5, 2)])
    path = Feature("path", "road", "concrete", path_line.buffer(1, cap_style="flat"),
                   {"highway": "footway", "surface": "paved"}, path_line)
    other = Feature("other", "road", "asphalt", other_line.buffer(1, cap_style="flat"),
                    {"highway": "footway", "surface": "asphalt"}, other_line)
    scenery = Scenery([path, other], shapely.STRtree([path.geometry, other.geometry]), box(-5, -5, 7, 8))
    expected = path.geometry.difference(other.geometry)
    assert expected.area < path.geometry.area
    assert _footway_service_surface(path, scenery, path.geometry).equals(expected)
    other.tags["footway"] = "crossing"
    assert _footway_service_surface(path, scenery, path.geometry).equals(path.geometry)


def test_surveyed_timber_deck_and_approach_have_separate_surface_role_from_furniture():
    bounds = box(0, 0, 20, 20)
    span = LineString([(5, 9), (12, 9)])
    approach = LineString([(12, 9), (19, 9)])
    deck = Feature("bridge", "bridge", "wood", span.buffer(1, cap_style="flat"), {},
                   centerline=span, deck_plane=(0., 0., 31.))
    path = Feature("approach", "road", "wood", approach.buffer(1, cap_style="flat"), {},
                   centerline=approach)
    bench = Feature("bench", "bench", "wood", Point(4, 3), {})
    scene = Scenery([deck, path, bench], shapely.STRtree([deck.geometry, path.geometry, bench.geometry]), bounds)
    scene.bridge_approaches[path.id] = [(np.array([12., 9.]), np.array(deck.deck_plane))]
    scene.walkable_wood = frozenset([deck.id, path.id])

    meshes = build_scenery(scene, bounds, Plane())
    decking = [mesh for kind, mesh in meshes if kind == "wood-deck"]
    furniture = [mesh for kind, mesh in meshes if kind == "wood"]

    assert decking and furniture
    assert max(mesh.bounds[1, 0] for mesh in decking) == 19
    assert min(mesh.bounds[0, 0] for mesh in decking) == 5
    assert max(mesh.bounds[1, 2] for mesh in furniture) < 4
