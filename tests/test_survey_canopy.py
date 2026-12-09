from types import SimpleNamespace

import numpy as np
import pytest
from shapely import Point, STRtree, box

from worldblox.canopy import infer_survey_canopy
from worldblox.grid import Tile
from worldblox.mapdata import Feature, Scenery, build_scenery


class Survey:
    def __init__(self, has_nir=True, height=12, vegetation=True):
        self.has_nir = has_nir
        self.height = height
        self.vegetation = vegetation

    def ground(self, x, z):
        return np.zeros_like(x)

    def patch(self, x, z):
        return np.hypot(x - 10.5, z - 10.5)

    def surface(self, x, z):
        d = self.patch(x, z)
        return np.where(d <= 5, self.height - d / 4, 0)

    def nir(self, x, z):
        if self.has_nir:
            return np.where((self.patch(x, z) <= 5) & self.vegetation, 150, 30)

    def color(self, x, z):
        return np.full(x.shape + (3,), 40)


def simple_grid(split=True):
    tiles = (
        [Tile(0, 0, (0, 0, 10, 22)), Tile(1, 0, (10, 0, 23, 22))]
        if split
        else [Tile(0, 0, (0, 0, 23, 22))]
    )
    return SimpleNamespace(tiles=lambda: tiles, polygon=box(0, 0, 23, 22))


def scenery(grid, features=()):
    return Scenery(
        list(features), STRtree([f.geometry for f in features]), grid.polygon
    )


def test_measured_crown_crosses_tile_boundary_without_duplicate_or_heldout_data():
    split, whole = simple_grid(), simple_grid(False)
    survey = Survey()
    actual, report = infer_survey_canopy(split, survey, [], scenery(split))
    _, unsplit = infer_survey_canopy(whole, survey, [], scenery(whole))
    assert report["accepted"] == unsplit["accepted"]
    assert len(report["accepted"]) == 1
    c = report["accepted"][0]
    assert c["east_south_m"] == [10.5, 10.5]
    assert c["height_m"] == 12 and 3 <= c["radius_m"] <= 5
    for t in split.tiles():
        crown = dict(build_scenery(actual, t.polygon, survey))["foliage"]
        assert crown.is_volume
        assert (
            t.bounds[0] - 1e-7
            <= crown.bounds[0, 0]
            <= crown.bounds[1, 0]
            <= t.bounds[2] + 1e-7
        )


@pytest.mark.parametrize("kind", ["building", "road", "waterway", "grove", "tree"])
def test_buildings_routes_water_woods_and_existing_crowns_exclude_new_crowns(kind):
    grid = simple_grid()
    survey = Survey()
    shape = box(9, 9, 11, 11)
    geom = Point(11, 11) if kind == "tree" else shape
    features = (
        []
        if kind == "building"
        else [Feature("w", kind, "water" if kind == "waterway" else "", geom, {})]
    )
    buildings = [("b", shape, {})] if kind == "building" else []
    _, report = infer_survey_canopy(grid, survey, buildings, scenery(grid, features))
    assert report["eligible_peaks"] == 1
    assert report["excluded_by_map_or_existing_crown"] == 1 and not report["accepted"]


@pytest.mark.parametrize(
    "survey", [Survey(has_nir=False), Survey(height=1.5), Survey(vegetation=False)]
)
def test_missing_or_inconsistent_height_and_spectral_evidence_creates_no_trees(survey):
    grid = simple_grid()
    original = scenery(grid)
    actual, report = infer_survey_canopy(grid, survey, [], original)
    assert actual is original and report["accepted"] == []


def test_measured_foliage_can_cross_path_while_stem_and_low_crowns_stay_clear():
    grid = simple_grid()
    path = Feature(
        "p", "road", "concrete", box(12.1, 6, 15, 15), {"highway": "footway"}
    )
    source = scenery(grid, [path])

    def measure(survey, active):
        _, result = infer_survey_canopy(grid, survey, [], source, over_paths=active)
        return result["accepted"][0]["radius_m"]

    assert measure(Survey(), False) < 1.6 < measure(Survey(), True)
    assert measure(Survey(height=6), True) == measure(Survey(height=6), False)
    missing, result = infer_survey_canopy(
        grid, Survey(has_nir=False), [], source, over_paths=True
    )
    assert missing is source and result["accepted"] == []


@pytest.mark.parametrize(
    "kind,tag", [("road", "residential"), ("steps", "steps"), ("bridge", "footway")]
)
def test_overhang_keeps_full_setback_at_other_routes(kind, tag):
    grid = simple_grid()
    way = Feature("p", kind, "concrete", box(12.1, 6, 15, 15), {"highway": tag})
    source = scenery(grid, [way])
    _, baseline = infer_survey_canopy(grid, Survey(), [], source)
    _, candidate = infer_survey_canopy(grid, Survey(), [], source, over_paths=True)
    assert candidate["accepted"] == baseline["accepted"]


def test_optional_path_pass_preserves_submillimeter_radius_at_an_unrelated_wall():
    grid = simple_grid()
    wall = Feature("w", "wall", "stone", box(12.5697, 6, 14, 15), {})
    distant_path = Feature(
        "p", "road", "concrete", box(20, 2, 21, 8), {"highway": "path"}
    )
    source = scenery(grid, [wall, distant_path])
    _, regular = infer_survey_canopy(grid, Survey(), [], source)
    _, expanded = infer_survey_canopy(grid, Survey(), [], source, over_paths=True)
    assert regular["accepted"][0]["radius_m"] == 2.0195
    assert regular["accepted"] == expanded["accepted"]


def test_canopy_augmentation_preserves_fitted_paving_and_bridge_connections():
    grid = simple_grid()
    source = scenery(grid)
    source.low_relief_paving = True
    source.deck_surfaces["deck"] = [(box(0, 0, 2, 3), {"plane": [0., 0., 4.]})]
    source.bridge_approaches["approach"] = [(np.array([0., 2.]), np.array([0., 0., 4.]))]

    candidate, report = infer_survey_canopy(grid, Survey(), [], source, over_paths=True)

    assert report["accepted"]
    assert candidate.low_relief_paving
    assert candidate.deck_surfaces == source.deck_surfaces
    (location, plane), = candidate.bridge_approaches["approach"]
    np.testing.assert_array_equal(location, [0., 2.])
    np.testing.assert_array_equal(plane, [0., 0., 4.])
