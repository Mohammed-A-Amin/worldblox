import numpy as np
import trimesh
from shapely import STRtree
from shapely.geometry import LineString, box

from worldblox.mapdata import Feature, Scenery, _pedestrian_passage
from worldblox.passages import passage_shell


def test_pedestrian_passage_requires_ground_level_and_non_indoor_way():
    base = {"highway": "steps", "tunnel": "building_passage"}
    assert _pedestrian_passage(base)
    for override in ({"layer": "-1"}, {"level": "1"}, {"indoor": "yes"}, {"highway": "service"}, {"tunnel": "yes"}):
        assert not _pedestrian_passage({**base, **override})


def test_carve_clearance_and_preserve_low_roof():
    class Survey:
        def ground(self, x, z):
            return np.zeros_like(x)

    line = LineString([(-6, 0), (6, 0)])
    route = Feature("w1", "road", "brick", line.buffer(1, cap_style="flat"), {}, line)
    footprint = box(-5, -5, 5, 5)
    scenery = Scenery([route], STRtree([route.geometry]), footprint, passage_links={"w1": []})
    for top in (6, 2.9):
        shell = trimesh.creation.box(extents=(10, top+1, 10))
        shell.apply_translation([0, (top-1)/2, 0])
        mesh, records = passage_shell(shell, footprint, Survey(), scenery)
        if top == 6:
            assert records[0]["way"] == "w1"
            assert mesh.is_volume
            assert mesh.contains([[0, 1.6, 0], [0, 4, 0], [0, 1.6, 3]]).tolist() == [False, True, True]
        else:
            assert mesh is shell
            assert records == []


def test_ground_level_passage_paving_relation():
    from worldblox.mapdata import _surface_candidate

    area = dict(type="multipolygon", highway="pedestrian", area="yes", tunnel="building_passage")
    assert _surface_candidate(area, building_passages=True)
    assert not _surface_candidate({**area, "level": "-1"}, building_passages=True)
