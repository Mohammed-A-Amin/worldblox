"""Regression coverage for the optional stadium geometry recipe."""

from pathlib import Path
import runpy

import numpy as np
from shapely.geometry import Point, Polygon, box

from worldblox.experiment import mesh_heights


def test_fitted_bowl_preserves_center_and_uses_closed_walkable_sectors():
    recipe = runpy.run_path(
        str(Path(__file__).parents[1] / "research/berkeley/accuracy-pilot/stadium_refinement.py")
    )

    class Survey:
        @staticmethod
        def ground(x, z):
            return np.zeros_like(x, dtype=float)

        @staticmethod
        def surface(x, z):
            return np.maximum(0, (np.hypot(x, z) - 34) * .39) + 1.70

    outer = Point(0, 0).buffer(60, quad_segs=20)
    inner = Point(0, 0).buffer(34, quad_segs=18)
    footprint = Polygon(outer.exterior.coords, [inner.exterior.coords])
    bowl = recipe["fit_bowl"](footprint, box(-23, -11, 23, 11), Survey())
    assert bowl is not None
    pieces, benches, rows = recipe["bowl_meshes"](bowl, Survey())
    assert rows >= 18
    assert benches is not None
    assert len(pieces) == 48
    assert all(mesh.is_watertight and mesh.is_volume for _, mesh in pieces)
    center_probes = np.array([[0, 0]])
    assert not any(np.isfinite(mesh_heights(mesh, center_probes)[0]) for _, mesh in pieces)
    seat_heights = bowl.height_at(np.array([[50, 0], [37, 0]]))
    assert seat_heights[0] > seat_heights[1] + 4


def test_field_turf_is_level_and_covered_within_mapped_football_pitch():
    recipe = runpy.run_path(
        str(Path(__file__).parents[1] / "research/berkeley/accuracy-pilot/stadium_refinement.py")
    )

    class Bowl:
        base = 124.

    pitch = box(0, 0, 109.8, 48.8)
    pieces, lines = recipe["field_meshes"](pitch, Bowl(), 124.08)
    assert lines == 21
    assert {name for name, _ in pieces} == {"pitch", "yardlines", "goalposts"}
    turf = dict(pieces)["pitch"]
    samples = np.array([[1, 1], [60, 25], [108, 47]])
    assert turf.is_volume
    assert np.allclose(mesh_heights(turf, samples), 124.13)
    assert np.allclose(turf.bounds[:, [0, 2]], [[0, 0], [109.8, 48.8]])
