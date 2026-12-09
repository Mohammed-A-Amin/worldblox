import importlib
from pathlib import Path

import numpy as np
import pytest
from shapely import STRtree, box
import trimesh

from worldblox.architectural_facade import WallFrame


@pytest.fixture
def facade_modules(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "research/berkeley/accuracy-pilot"
    monkeypatch.syspath_prepend(str(folder))
    return importlib.import_module("ground_photo_facades"), importlib.import_module("facade_detail")


def test_two_photo_replacements_and_procedural_window_cut_shared_wall_once(facade_modules):
    photos, cutter = facade_modules
    frame = WallFrame.from_edge([0, 0], [10, 0])
    # All apertures lie inside the same outward wall triangle.
    procedural = box(1, 1, 2, 2)
    photographed = [box(3, 1, 5, 3), box(1, 5, 2, 6)]
    source = trimesh.Trimesh(vertices=frame.position([[0, 0], [0, 10], [10, 0]], 0),
                             faces=[[0, 1, 2]], process=False)
    walls = [(frame, [procedural], STRtree([procedural]))]
    photo_cut = [(frame, photographed, STRtree(photographed))]

    photos.merge_photo_cut(walls, photo_cut)
    clipped, removed = cutter.cut_openings(source, np.eye(4), walls)

    assert removed == pytest.approx(procedural.area + sum(scope.area for scope in photographed))
    assert clipped.area == pytest.approx(source.area - removed)


def test_overlapping_inferred_window_cannot_fill_photographed_wall(facade_modules):
    photos, _ = facade_modules
    frame = WallFrame.from_edge([0, 0], [10, 0])
    procedural = box(1, 1, 3, 3)
    photographed = box(2, 2, 4, 4)
    walls = [(frame, [procedural], STRtree([procedural]))]

    with pytest.raises(ValueError, match="overlaps the ground-photo replacement"):
        photos.merge_photo_cut(walls, [(frame, [photographed], STRtree([photographed]))])
