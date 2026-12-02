"""Ray-test original and guarded GLB terrain against the raw independent survey; verify landmark payloads."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.street_review import surface_heights, surface_meshes
from worldblox.survey import prepare_survey


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("candidate", type=Path)
    a = cli.parse_args()
    base = Path("build/berkeley-groundcover-canopy")
    old = base / "with-south-hall.glb"
    meta = json.loads((base / "manifest.json").read_text())
    placed = json.loads((base / "with-south-hall.json").read_text())
    grid = Grid(meta["bounds_wsen"], meta["tile_size_m"])
    origin = np.array(meta["assembled_origin_east_up_south_m"])
    cache = Path(".cache/worldblox")
    survey = prepare_survey(grid, cache)
    bench = load(Path("research/terrain-fit/evaluate.py"), "fit_reference")
    loader = load(
        Path("research/berkeley/south-hall/place_in_campus.py"), "proof_against_release"
    )
    originals, final = [loader.read_glb(p) for p in (old, a.candidate)]
    sigs = [loader.scene_signatures(pair) for pair in (originals, final)]
    assert sigs[0].keys() == sigs[1].keys()
    changes = []
    matched = []
    for k in sigs[0]:
        assert np.array_equal(sigs[0][k][1], sigs[1][k][1])
        (matched if sigs[0][k][0] == sigs[1][k][0] else changes).append(k)
    hall = placed["inserted_nodes"]
    assert len(hall) == 58 and all(k in matched for k in hall)
    points, n = bench.benchmark.ground_returns(
        cache, grid, bench.benchmark.stable_cells(survey)
    )
    own = (points[:, :2] // grid.tile_size).astype(int)
    scene = [trimesh.load(p, force="scene", process=False) for p in (old, a.candidate)]
    errors = {}
    total = 0
    peak = 0
    for tile in grid.tiles():
        selected = (own[:, 0] == tile.col) & (own[:, 1] == tile.row)
        obs = points[selected]
        meshes = [surface_meshes(s, tile.key, set())["ground"] for s in scene]
        for m in meshes:
            assert m.is_watertight and m.is_winding_consistent
        peak = max(peak, len(meshes[1].faces))
        total += len(meshes[1].faces)
        if not len(obs):
            continue
        for label, mesh in zip(("original", "candidate"), meshes, strict=True):
            h = surface_heights(mesh, obs[:, :2] - origin[[0, 2]]) + origin[1]
            assert np.isfinite(h).all()
            err = h - obs[:, 2]
            for zone in (
                "all",
                "west" if tile.col < 5 else "east" if tile.col > 5 else "buffer",
            ):
                errors.setdefault(zone, {}).setdefault(label, []).append(err)
    write_json(
        a.output,
        {
            "original_sha256": loader.sha(old.read_bytes()),
            "candidate_sha256": loader.sha(a.candidate.read_bytes()),
            "verified_landmark_node_signatures": len(hall),
            "matching_original_mesh_signatures": len(matched),
            "changed_mesh_signatures": len(changes),
            "changed_node_suffix_examples": sorted(changes)[:8],
            "all_node_transforms_identical": len(sigs[0]),
            "original_images": len(originals[0]["images"]),
            "candidate_images": len(final[0]["images"]),
            "explicit_tangent_streams": sum(
                "TANGENT" in prim["attributes"]
                for m in final[0]["meshes"]
                for prim in m["primitives"]
            ),
            "peak_mesh_triangles": max(
                len(m.faces) for m in scene[1].geometry.values()
            ),
            "closed_terrain_triangles": total,
            "peak_closed_terrain_tile_triangles": peak,
            "verified_watertight_terrain_tiles": grid.cols * grid.rows,
            "metrics": {
                g: {k: bench.summary(np.concatenate(v)) for k, v in m.items()}
                for g, m in errors.items()
            },
            "evaluated_survey_nodes": n,
            "raw_ground_returns": len(points),
        },
    )


if __name__ == "__main__":
    main()
