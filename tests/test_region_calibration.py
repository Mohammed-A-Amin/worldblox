import json
from typing import ClassVar

import numpy as np
import pytest
from scipy.spatial import cKDTree
from shapely.geometry import box

from worldblox import region_calibration as cal
from worldblox.grid import Grid
from worldblox.policy import read_program


class Synthetic:
    """Optical and older-flight access would fail this fixture."""

    provenance: ClassVar[dict] = {
        "primary_lidar": {
            "dataset": "example",
            "snapshot_manifest_sha256": "flight",
            "raster_sha256": "raster",
        }
    }

    def ground(self, x, z):
        return np.zeros_like(x)

    def surface(self, x, z):
        return 20 + 0.15 * x + 0.06 * z

    def color(self, x, z):
        pytest.fail("Read an image")

    def reference_surface(self, x, z):
        pytest.fail("Read an older survey")


def corpus():
    grid = Grid((0, 0, 0.020, 0.020))
    features = []
    for zone, start in (("west", 25), ("east", 1400)):
        for row in range(12):
            z = 10 + 150 * row
            features.append((f"{zone}{row}", box(start, z, start + 30, z + 30), {}))
    return grid, features


def test_entire_sources_spatial_clearance_and_lidar_only():
    grid, features = corpus()
    features.extend(
        [
            ("same.0", box(65, 60, 90, 85), {}),
            ("same.1", box(1490, 60, 1515, 85), {}),
            ("crosses", box(0.6 * grid.width - 10, 20, 0.6 * grid.width + 20, 60), {}),
            ("explicit-part", box(140, 60, 170, 90), {"building:part": "yes"}),
        ]
    )
    (dev, val), _ = cal._split_cases(grid, Synthetic(), features, (100, 100))
    assert len(dev) == len(val) == 12
    for prefix, cases in (("west", dev), ("east", val)):
        for case in cases:
            assert case.feature_id.startswith(prefix)
            samples = case.building.samples
            dist, _ = cKDTree(samples.xy[case.train_mask]).query(case.targets_xy)
            assert min(dist) > cal.GUARD_M
            assert not np.any(samples.ndvi)
            assert np.array_equal(
                case.targets_z, Synthetic().surface(*case.targets_xy.T)
            )


def test_geometry_scores_are_from_actual_exported_roofs():
    grid, features = corpus()
    (dev, _), _ = cal._split_cases(grid, Synthetic(), features, (2, 2))
    m = cal.evaluate_policy(dev, cal.DEFAULT_POLICY, detail=True)
    assert m["buildings"] == 2 and m["coverage"] == 1.0
    assert m["samples"] == sum(len(c.targets_xy) for c in dev)
    assert m["triangles"] > 0 and 0 < m["median_abs_m"] < 1


@pytest.mark.parametrize(
    "regress, should_promote",
    [("none", True), ("coverage", False), ("loss", False), ("p90", False)],
)
def test_grade_winner_once_and_promote_only_confirmed_improvements(
    monkeypatch, regress, should_promote
):
    grid, features = corpus()
    validations = []

    def grade(cases, model, *, detail):
        validating = cases[0].feature_id.startswith("east")
        if validating:
            validations.append(model.name)
        candidate = model.name.startswith("roof-n")
        error = 1 if candidate else 2
        lost_coverage = candidate and regress == "coverage"
        if validating and candidate and regress == "loss":
            error = 3
        p90 = 4 if validating and candidate and regress == "p90" else error
        return {
            "triangles": 100,
            "p90_abs_m": p90,
            "median_abs_m": error,
            "per_building": [
                {
                    "feature_id": c.feature_id,
                    "median_abs_m": error,
                    "p90_abs_m": p90,
                    "coverage": 0.9 if lost_coverage else 1.0,
                    "samples": len(c.targets_xy),
                }
                for c in cases
            ],
        }

    monkeypatch.setattr(cal, "evaluate_policy", grade)
    out, program = cal.calibrate_region(grid, Synthetic(), features, map_digest="osm")
    assert out["decision"]["promoted"] == should_promote
    assert len(validations) == 3
    assert set(validations) == {
        "r3-a6",
        "handwritten",
        out["development_winner"]["name"],
    }
    assert read_program(program).name == out["decision"]["deployed"]
    if should_promote:
        cal.validate_scope(program, grid, Synthetic.provenance)
        for wrong_source in (
            {},
            {
                "primary_lidar": Synthetic.provenance["primary_lidar"]
                | {"raster_sha256": "different"}
            },
        ):
            with pytest.raises(ValueError):
                cal.validate_scope(program, grid, wrong_source)
        with pytest.raises(ValueError):
            cal.validate_scope(program, Grid((1, 1, 1.02, 1.02)), Synthetic.provenance)
    else:
        assert program == json.loads(cal.FROZEN.read_text())
        cal.validate_scope(program, Grid((1, 1, 1.02, 1.02)), {})


def test_triangulation_or_target_budget_change_is_an_error():
    row = {"feature_id": "a", "samples": 40, "coverage": 1}
    control = {"per_building": [row], "triangles": 34}
    for mismatch in (
        control | {"triangles": 35},
        control | {"per_building": [row | {"samples": 39}]},
    ):
        with pytest.raises(ValueError, match="budgets"):
            cal._coverage_gate(control, mismatch)
