import json
from hashlib import sha256

import numpy as np
import pytest
import trimesh
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, box

from worldblox.experiment import mesh_heights
from worldblox.export import store_glb, write_json
from worldblox.grid import Grid, Tile
from worldblox.mapdata import Feature, Scenery, build_scenery
from worldblox.street_review import (
    classify,
    inspect_routes,
    sample_line,
    samples_by_material,
)
from worldblox.terrain import terrain_mesh


def test_ordinary_road_follows_actual_terrain_triangles_across_a_steep_ridge():
    class Ridge:
        def ground(self, x, z):
            return np.maximum(0, 3 - np.abs(x - 4.48)) * (0.5 + 0.1 * z)

        def color(self, x, z):
            return None

    survey = Ridge()
    tile = Tile(0, 0, (0, 0, 13.44, 8.96))
    line = LineString([(1, 2), (12, 7)])
    area = line.buffer(0.7, cap_style="flat")
    scenery = Scenery(
        [Feature("w1", "road", "pavers", area, {}, line)], STRtree([area]), tile.polygon
    )
    ground, posts = terrain_mesh(tile, survey)
    road = dict(build_scenery(scenery, tile.polygon, survey, posts))["pavers"]
    points = np.array(
        [
            line.interpolate(t, normalized=True).coords[0]
            for t in np.linspace(0.01, 0.99, 61)
        ]
    )
    assert road.is_volume
    np.testing.assert_allclose(
        mesh_heights(road, points) - mesh_heights(ground, points), 0.20, atol=2e-6
    )


def test_sampling_keeps_short_segments_and_clipped_parts():
    line = MultiLineString([[(0, 0), (10, 0), (10.1, 0)], [(20, 2), (22, 2)]])
    samples = list(sample_line(line.intersection(box(1, -1, 21, 3))))
    assert np.allclose(samples, [[3.25, 0], [7.75, 0], [10.05, 0], [20.5, 2]])


def test_way_exactly_on_internal_border_has_one_owner():
    grid = Grid((0, 0, 0.00017, 0.00007), 10)
    line = LineString([(10, 2), (10, 6)])
    area = line.buffer(0.8)
    scenery = Scenery(
        [Feature("w1", "road", "wood", area, {}, line)], STRtree([area]), grid.polygon
    )
    west, east = list(grid.tiles())
    assert not samples_by_material(scenery, west, grid)
    assert len(samples_by_material(scenery, east, grid)["wood"]) == 1


def test_classification_distinguishes_missing_ground_from_shallow_intersection():
    assert classify(np.nan, 6) == "terrain_unavailable"
    assert classify(6, np.nan) == "route_material_missing"
    assert classify(6, 5.99) == "material_present_at_or_above_terrain"
    assert classify(6, 5.97) == "below_terrain"


def route_fixture(directory):
    grid = Grid((0, 0, 0.00017, 0.00007), 10)
    url = "https://api.openstreetmap.org/api/0.6/map.json?bbox=test"
    points = [(-2, 4), (10.5, 4), (10.6, 4), (21, 4), (16, 6), (16.1, 6)]
    elements = []
    for i, (x, z) in enumerate(points):
        lon, lat = grid.lonlat(x, z)
        elements.append({"type": "node", "id": i, "lon": float(lon), "lat": float(lat)})
    for way, nodes in ((20, [0, 1, 2, 3]), (21, [4, 5])):
        elements.append(
            {"type": "way", "id": way, "nodes": nodes, "tags": {"highway": "footway"}}
        )
    raw = json.dumps({"elements": elements}).encode()
    (directory / "osm").mkdir()
    source = directory / "osm" / (sha256(url.encode()).hexdigest()[:24] + ".json")
    source.write_bytes(raw)
    write_json(
        directory / "sources.json",
        {"map": {"responses_sha256": {url: sha256(raw).hexdigest()}}},
    )
    entries = []
    for tile in grid.tiles():
        west, north, east, south = tile.bounds
        width, length = east - west, south - north
        scene = trimesh.Scene()

        for name, extent, top in (
            ("ground", width, 2),
            ("concrete_0", 4 if tile.col else width, 1 if tile.col else 2.1),
        ):
            mesh = trimesh.creation.box(extents=(extent, 0.2, length))
            matrix = trimesh.transformations.translation_matrix(
                [extent / 2, top - 0.1, length / 2]
            )
            scene.add_geometry(mesh, node_name=tile.key + "_" + name, transform=matrix)

        filename = tile.key + ".glb"
        entries.append(
            {
                "id": tile.key,
                "bounds_east_south_m": tile.bounds,
                "glb": filename,
                "sha256": store_glb(scene, directory / filename),
            }
        )
    write_json(
        directory / "manifest.json",
        {"bounds_wsen": grid.bounds, "tile_size_m": 10, "tiles": entries},
    )
    return source


def test_review_reads_mesh_transforms_and_each_crossing_and_short_way(tmp_path):
    route_fixture(tmp_path)
    result = inspect_routes(tmp_path, tmp_path)
    assert result["totals"]["tiles"] == 2
    assert result["totals"]["ways"] == 2
    crossing, short = result["ways"]
    assert crossing["tiles"] == ["r00_c00", "r00_c01"]
    assert crossing["samples"]["material_present_at_or_above_terrain"] == 2
    assert crossing["samples"]["below_terrain"] >= 2
    assert crossing["samples"]["route_material_missing"] >= 1
    assert all(
        f["depth_m"] == pytest.approx(1.0)
        for f in crossing["findings"]
        if f["state"] == "below_terrain"
    )
    assert short["samples"] == {"route_material_missing": 1}
    assert short["findings"][0]["east_m"] == pytest.approx(16.05)


@pytest.mark.parametrize("target", ["source", "tile"])
def test_review_rejects_modified_snapshot(tmp_path, target):
    source = route_fixture(tmp_path)
    (source if target == "source" else tmp_path / "r00_c00.glb").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inspect_routes(tmp_path, tmp_path)
