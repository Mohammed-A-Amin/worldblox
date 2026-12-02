import json

import pytest

from worldblox.review_groups import group_review


def roof(fid, tile, west, east, error, hits=25):
    screened = {
        "status": "measured" if hits >= 20 else "sparse",
        "p90_absolute_m": error,
        "mesh_hits": hits,
    }
    return {
        "id": fid,
        "owner_tile": tile,
        "mesh_bounds_east_up_south_m": [[west, 0, 0.1], [east, 5, 0.9]],
        "clipped_at_selection": False,
        "independent_roof": {"status": "measured", "screened": screened},
    }


def environment(buried=0, reference=20):
    return {
        "terrain": {
            "grid_samples": 30,
            "exported_ground_hits": 30,
            "independent_ground": {
                "compared_samples": reference,
                "p90_absolute_m": 0.2 if reference else None,
            },
        },
        "routes": {
            "by_kind": {
                "steps": {
                    "material_present_at_or_above_terrain": 10 - buried,
                    "below_terrain": buried,
                }
            }
        },
        "water": {
            "mapped_positions": 0,
            "exported_water_hits": 0,
            "at_or_above_ground": 0,
        },
        "groundcover": {
            "mapped_positions": 10,
            "material_hits": 10,
            "at_or_above_ground": 10,
        },
        "vegetation": {
            "proxy_assessable_samples": 0,
            "tall_green_reference_samples": 0,
            "reference_without_exported_crown": 0,
            "exported_crown_outside_reference_proxy": 0,
        },
    }


def write_review(directory, features, tiles, fallback=False):
    base = {"assembly_sha256": "abc", "bounds_wsen": [0, 0, 3, 1]}
    (directory / "summary.json").write_text(json.dumps(base))
    (directory / "environment.json").write_text(
        json.dumps(
            {
                **base,
                "tiles": tiles,
                "survey_snapshot_ids": {"global_snapshot_sha256": "d"}
                if fallback
                else {},
            }
        )
    )
    (directory / "buildings.json").write_text(
        json.dumps(
            {
                **base,
                "features": features,
                "earlier_lidar_snapshot_sha256": None if fallback else "q",
            }
        )
    )
    queue = [
        {
            "assembly_sha256": "abc",
            "kind": "environment",
            "tile": key,
            "tile_bounds_east_south_m": [i, 0, i + 1, 1],
        }
        for i, key in enumerate(tiles)
    ]
    queue.extend(
        {
            "assembly_sha256": "abc",
            "kind": "building",
            "tile": f["owner_tile"],
            "id": f["id"],
            "facade_status": "no_registered_reference",
        }
        for f in features
    )
    (directory / "work-queue.jsonl").write_text(
        "".join(json.dumps(q) + "\n" for q in queue)
    )


def test_hidden_tiles_siblings_and_spanning_extents_do_not_leak(tmp_path):
    features = [
        roof("w1", "a", 0.1, 0.3, 3),
        roof("w2", "b", 1.1, 1.3, 8),
        roof("w3", "b", 1.0, 1.4, 0.2),
        roof("w4.0", "b", 1.2, 1.4, 90),
        roof("w4.1", "c", 2.4, 2.6, 99),
        roof("w5", "b", 1.9, 2.01, 555),
        roof("secret", "c", 2.5, 2.7, 500),
    ]
    regions = {"a": environment(2), "b": environment(), "c": environment(9)}
    write_review(tmp_path, features, regions)
    result = group_review(tmp_path, ["b", "a", "a"])
    assert result["development_tiles"] == ["a", "b"]
    by = {p["mechanism"]: p for p in result["packets"]}
    assert by["roof_epoch_or_geometry"]["representative"]["id"] == "w1"
    assert by["roof_epoch_or_geometry"]["hard_case"]["id"] == "w2"
    assert by["roof_epoch_or_geometry"]["passing_control"]["id"] == "w3"
    assert by["steps_buried"]["hard_case"]["tile"] == "a"
    assert by["steps_buried"]["passing_control"]["tile"] == "b"
    assert result["evidence_gaps"]["roof_parents_clipped_or_cross_boundary"] == 2
    assert all(x not in json.dumps(result) for x in ["secret", "w4", "w5", "555"])
    features[-1]["independent_roof"] = {"status": "invalid_hidden_data"}
    regions["c"]["routes"] = {"by_kind": {"off_limits": {"impossible": 99}}}
    write_review(tmp_path, features, regions)
    assert group_review(tmp_path, ["a", "b"]) == result


def test_unmeasured_sibling_cannot_supply_a_passing_control(tmp_path):
    features = [
        roof("w1.0", "a", 0.2, 0.5, 0.1),
        roof("w1.1", "a", 0.3, 0.6, 8, hits=2),
        roof("w2", "a", 0.2, 0.6, 7),
    ]
    write_review(tmp_path, features, {"a": environment()})
    result = group_review(tmp_path, ["a"])
    packet = result["packets"][0]
    assert packet["hard_case"] == packet["representative"]
    assert packet["passing_control"] is None
    assert result["evidence_gaps"]["roof_feature_sparse"] == 1
    assert result["evidence_gaps"]["roof_parents_partial_no_confirmed_failure"] == 1


def test_coarse_inputs_are_insufficient_and_misses_differ_from_burials(tmp_path):
    tile = environment(reference=0)
    tile["groundcover"] = {
        "mapped_positions": 10,
        "material_hits": 6,
        "at_or_above_ground": 5,
    }
    features = [roof("w1", "a", 0.2, 0.3, 0)]
    features[0]["independent_roof"] = {"status": "ungraded_no_independent_survey"}
    write_review(tmp_path, features, {"a": tile}, fallback=True)
    result = group_review(tmp_path, ["a"])
    assert result["source_mode"] == "global_coarse_fallback"
    assert not result["independent_roof_survey_available"]
    assert result["evidence_gaps"]["roof_feature_ungraded_no_independent_survey"] == 1
    actual = {p["mechanism"]: p["hard_case"] for p in result["packets"]}
    assert actual["groundcover_buried"]["flagged_samples"] == 1
    assert actual["groundcover_missing"]["flagged_samples"] == 4
    assert "roof_epoch_or_geometry" not in actual


def test_unobserved_empty_region_and_invalid_scope(tmp_path):
    tile = environment(reference=0)
    tile["routes"]["by_kind"] = {}
    write_review(tmp_path, [], {"a": tile}, fallback=True)
    result = group_review(tmp_path, ["a"])
    assert result["packets"] == []
    assert result["evidence_gaps"] == {
        "canopy_tiles_no_assessable_reference": 1,
        "terrain_tiles_no_reference": 1,
    }
    for invalid in ([], ["missing"]):
        with pytest.raises(ValueError, match="development tile"):
            group_review(tmp_path, invalid)
    with (tmp_path / "summary.json").open("w") as f:
        json.dump({"assembly_sha256": "different", "bounds_wsen": [0, 0, 3, 1]}, f)
    with pytest.raises(ValueError, match="identity"):
        group_review(tmp_path, ["a"])


def test_distinct_child_way_ids_cannot_cross_a_hidden_parent(tmp_path):
    first = {**roof("w101", "a", 0.2, 0.6, 8), "parent_id": "r100"}
    other = {**roof("w170", "b", 1.2, 1.6, 4), "parent_id": "r100"}
    write_review(tmp_path, [first, other], {"a": environment(), "b": environment()})
    result = group_review(tmp_path, ["a"])
    assert result["evidence_gaps"]["roof_parents_clipped_or_cross_boundary"] == 1
    assert not result["packets"]
