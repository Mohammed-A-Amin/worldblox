import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely import LineString, STRtree, box

from worldblox.experiment import mesh_heights
from worldblox.grid import Tile
from worldblox.mapdata import Feature, Scenery
from worldblox.terrain import TerrainFaces, terrain_mesh


detail = runpy.run_path(str(
    Path(__file__).parents[1] / "research/berkeley/accuracy-pilot/ground_refinement.py"
))


def test_stair_repair_keeps_outer_grade_and_makes_a_supported_way():
    tile = Tile(0, 0, (0., 0., 12., 12.))
    x, z = np.meshgrid(np.linspace(0, 12, 7), np.linspace(0, 12, 7))
    y = 2.5 + .07*x + .02*z
    terrain = TerrainFaces(tile.bounds, y)
    survey = SimpleNamespace(terrain_color=lambda *xy: np.tile([100, 120, 90], (len(xy[0]), 1)))
    source, _ = terrain_mesh(tile, survey, post_grid=(x, z, y))
    start, along, across = np.array([3.15, 4.44]), np.array([1., 0.]), np.array([0., 1.])
    length, width = 3.0, .69
    box = detail["rect"]
    footprint = box(start, along, across, 0, length, width)
    shoulder = box(start, along, across, -.36, length+.36, width+.36)
    points = np.array([[3.3, 4.5], [4.6, 4.6], [5.98, 4.5]])
    flight = detail["Flight"](
        SimpleNamespace(id="test"), tile, start, along, across, length, width,
        np.array([2.58,2.73,2.88]), footprint, shoulder, [], np.zeros(3), points,
    )

    repaired = detail["sculpt_terrain"](terrain, [flight], source, tile, np.zeros(3))
    stair = detail["stair_solid"](flight, terrain)
    assert repaired is not None and repaired.is_volume and stair.is_volume
    assert not np.any(np.isnan(mesh_heights(repaired, points)))
    assert np.all(mesh_heights(repaired, points)<flight.deck(points)-.025)
    np.testing.assert_allclose(mesh_heights(stair, points), flight.deck(points), atol=1e-6)
    assert stair.bounds[0,1]<mesh_heights(repaired, points).min()
    separated = np.array([[.4,.4],[.5,5],[7,4],[4,5.9],[11.9,9.2]])
    np.testing.assert_allclose(mesh_heights(repaired,separated),terrain.height(separated),atol=1e-6)


def test_tagged_sidewalk_yields_to_mapped_side_and_building_geometry():
    streetscape = runpy.run_path(str(Path(__file__).parents[1] /
                                     "research/berkeley/accuracy-pilot/streetscape.py"))
    line = LineString([(0, 0), (20, 0)])
    road = Feature("road", "road", "asphalt", line.buffer(2., cap_style="flat"),
                   {"highway": "residential", "sidewalk": "both", "sidewalk:left": "separate"}, line)
    building = box(5, 1.8, 12, 4.2)
    scenery = Scenery([road], STRtree([road.geometry]), box(0, -5, 20, 5))
    result, report = streetscape["tagged_sidewalks"](scenery, [("building", building, {})])
    sidewalk = result.features[-1]
    assert report["sidewalks"] == 1 and sidewalk.tags["side"] == "right"
    assert sidewalk.geometry.intersection(building).area == 0
    assert sidewalk.geometry.intersection(road.geometry).area == 0
    assert sidewalk.geometry.bounds[1] > 0
