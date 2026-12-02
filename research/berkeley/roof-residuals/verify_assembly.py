"""Independently reload and grade a roof candidate, checking geometry and shared assets."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import trimesh
from assembly import RoofAssembly
from evaluate import REGION

from worldblox.campus_building_grade import (
    _world_mesh,
    feature_nodes,
    independent_roof_grade,
)
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def verify(candidate, results):
    original = REGION / "with-south-hall.glb"
    raw_original, raw_candidate = original.read_bytes(), candidate.read_bytes()
    before, after = RoofAssembly(raw_original), RoofAssembly(raw_candidate)
    assert after.binary[: len(before.binary)] == before.binary, (
        "Modified original binary payload"
    )
    for key in before.tree:
        if key not in {"meshes", "buffers", "accessors", "bufferViews"}:
            assert after.tree[key] == before.tree[key], key
    for key in ("accessors", "bufferViews"):
        assert before.tree[key] == after.tree[key][: len(before.tree[key])]
    assert len(before.tree["meshes"]) == len(after.tree["meshes"])
    changed = []
    for base, fit in zip(before.tree["meshes"], after.tree["meshes"], strict=True):
        if base == fit:
            continue
        changed.append(fit["name"])
        assert fit["name"].endswith("_building")
        assert len(base["primitives"]) == len(fit["primitives"]) == 1
        old, new = base["primitives"][0], fit["primitives"][0]
        assert {k: v for k, v in old.items() if k != "attributes"} == {
            k: v for k, v in new.items() if k != "attributes"
        }
        assert old["attributes"].keys() == new["attributes"].keys()
        assert {
            k for k, v in old["attributes"].items() if new["attributes"][k] != v
        } == {"POSITION", "NORMAL"}
    scene = trimesh.load(candidate, force="scene", process=False)
    baseline = trimesh.load(original, force="scene", process=False)
    max_shift, clearance = 0.0, float("inf")
    nominally_closed = 0
    for name in changed:
        mesh, old = scene.geometry[name], baseline.geometry[name]
        assert np.array_equal(mesh.faces, old.faces)
        assert np.array_equal(mesh.vertices[:, [0, 2]], old.vertices[:, [0, 2]])
        max_shift = max(
            max_shift, float(abs(mesh.vertices[:, 1] - old.vertices[:, 1]).max())
        )
        # Standard shells put the floor on a single bottom plane. Check the full
        # closed, geometrically welded mesh and clearance for every original top vertex.
        lowest = old.vertices[:, 1].min()
        roof = old.vertices[:, 1] > lowest + 1e-5
        assert np.all(mesh.vertices[~roof, 1] == old.vertices[~roof, 1])
        assert np.all(
            mesh.vertices[roof, 1]
            >= np.minimum(old.vertices[roof, 1], lowest + 0.4) - 2e-5
        )
        clearance = min(clearance, float(mesh.vertices[roof, 1].min() - lowest))
        v, inverse = np.unique(mesh.vertices, axis=0, return_inverse=True)
        welded = trimesh.Trimesh(v, inverse[mesh.faces], process=False)
        assert welded.is_volume, name
        nominally_closed += 1
    assert clearance > 0 and max_shift <= 1.50002
    source = json.loads((REGION / "manifest.json").read_bytes())
    placement = json.loads((REGION / "with-south-hall.json").read_bytes())
    rows = json.loads(results.read_bytes())
    assert sha256(raw_original).hexdigest() == rows["assembly_sha256"]
    grid = Grid(source["bounds_wsen"], source["tile_size_m"])
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    osm = load_map(grid, Path(".cache/osm"))[0]
    polygons = {i: p.intersection(grid.polygon) for i, p, _ in osm}
    origin = np.asarray(source["assembled_origin_east_up_south_m"])
    nodes = feature_nodes(scene, source["features"], placement)
    largest_grade_delta = 0
    verified_counts = {"features": 0, "scored_features": 0, "sites": 0}
    for row in rows["features"]:
        expected = row["comparison"].get("robust_fit", {"n": 0})
        fid = row["id"]
        actual = independent_roof_grade(
            _world_mesh(scene, nodes[fid], origin), polygons[fid], survey
        ).get("screened", {})
        assert actual.get("mesh_hits", 0) == expected["n"], fid
        if expected["n"]:
            diff = abs(actual["p90_absolute_m"] - expected["p90_absolute_m"])
            largest_grade_delta = max(diff, largest_grade_delta)
            assert diff < 1e-6, (fid, diff)
            verified_counts["sites"] += expected["n"]
            verified_counts["scored_features"] += expected["n"] >= 20
        verified_counts["features"] += 1
    return {
        "assembly_sha256": sha256(raw_candidate).hexdigest(),
        "original_assembly_sha256": rows["assembly_sha256"],
        "mesh_nodes": len(scene.graph.nodes_geometry),
        "adjusted_shell_nodes": len(changed),
        "closed_outward_adjusted_shells": nominally_closed,
        "min_shell_roof_above_floor_m": clearance,
        "max_vertex_shift_m": max_shift,
        "maximum_difference_from_receipt_in_p90_m": largest_grade_delta,
        **verified_counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    outcome = verify(args.candidate, args.results)
    args.output.write_text(json.dumps(outcome, sort_keys=True, indent=2) + "\n")
    print(json.dumps(outcome, indent=2))
