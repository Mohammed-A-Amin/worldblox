import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box

from worldblox.grid import Grid
from worldblox.mapdata import (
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
    out = _buildings_without_overdraw([parent, child])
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
