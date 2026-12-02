import json
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from tools.reconstruct_views import checked_inputs
from worldblox.build import load_policy
from worldblox.campus_review import photo_leads, scale_grade
from worldblox.grid import Grid
from worldblox.view_selection import Frame, frame_directions, pick_frames, sightlines


def test_exported_scale_catches_a_shifted_tile_even_with_same_span():
    grid = Grid([3, 2, 3.0002, 2.0002])
    scene = trimesh.Scene()
    cube = trimesh.creation.box([grid.width, 1, grid.height])
    name = "r00_c00_ground"
    scene.add_geometry(cube, node_name=name)
    manifest = {
        "bounds_wsen": list(grid.bounds),
        "tile_size_m": 143.36,
        "meters_per_stud": 0.28,
        "assembled_origin_east_up_south_m": [grid.width / 2, 80, grid.height / 2],
    }
    assert scale_grade(scene, manifest)["all_tile_bounds_pass"]
    t, key = scene.graph[name]
    moved = t.copy()
    moved[0, 3] += 1
    scene.graph.update(frame_to=name, matrix=moved, geometry=key)
    result = scale_grade(scene, manifest)
    assert not result["all_tile_bounds_pass"]
    assert result["max_tile_bbox_error_m"] == pytest.approx(1)
    with pytest.raises(ValueError, match="unit"):
        scale_grade(scene, {**manifest, "meters_per_stud": 1})


def test_footprint_index_and_capture_split_must_match():
    manifest = {
        "bounds_wsen": [0, 0, 1, 1],
        "features": [{"id": "w1", "owner": "r00_c00"}],
    }
    inventory = {
        "bounds_wsen": manifest["bounds_wsen"],
        "map_responses_sha256": {"url": "digest"},
        "buildings": {"w1": {"tile": "wrong", "candidate_files": []}},
    }
    with pytest.raises(ValueError, match="snapshot"):
        photo_leads(inventory, manifest, inventory["map_responses_sha256"])
    im = {"sha1": "a" * 40}
    with pytest.raises(ValueError, match="disjoint"):
        checked_inputs(
            {
                "construction": [im, {"sha1": "b" * 40}],
                "reserved_for_future_review": [im],
            }
        )


def test_nonlocal_and_unbound_region_policy_rejected_by_build(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"region_scope": {"bounds_wgs84": [0, 0, 1, 1]}}))
    with pytest.raises(ValueError, match="geographic"):
        load_policy(path)
    with pytest.raises(ValueError, match="identified"):
        load_policy(path, Grid(), SimpleNamespace(provenance={}))


def test_photos_behind_a_building_and_duplicate_looks_do_not_count():
    grid = Grid([3, 2, 3.001, 2.001])
    camera = Frame("shot", "seq", np.array([25, 50]), 90, "reported_heading", 5)
    target = ("w1", box(45, 45, 55, 55), {})
    hits, _ = sightlines([camera], [target], grid)
    assert hits["shot"]
    blocked, _ = sightlines([camera], [target, ("w2", box(35, 42, 40, 58), {})], grid)
    assert not any(p.startswith("w1/") for p in blocked.get("shot", {}))
    chosen, coverage = pick_frames(
        {"1": {"wall": 15}, "2": {"wall": 16}, "3": {"wall": 35}}, 3
    )
    assert [x["frame"] for x in chosen] == ["1", "3"]
    assert len(coverage["wall"]) == 2


def test_zero_headings_without_motion_do_not_create_north_facing_views():
    grid = Grid([3, 2, 3.001, 2.001])
    row = {
        "projection": "PLANE",
        "sequenceId": "seq",
        "sequenceIndex": 1,
        "heading": 0,
        "gpsAccuracy": 4,
        "id": "id",
        "lng": 3,
        "lat": 2,
    }
    assert frame_directions(grid, [row]) == []
    moving = frame_directions(
        grid, [row, {**row, "id": "other", "sequenceIndex": 2, "lng": 3.00009}]
    )
    assert len(moving) == 2
    assert all(
        f.direction_source == "inferred_travel_direction" and abs(f.heading - 90) < 1
        for f in moving
    )
