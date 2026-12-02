"""Compare ground under mapped stair centerlines to a separate LiDAR capture."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.grid import Grid
from worldblox.street_review import (
    pinned_scenery,
    samples_by_material,
    surface_heights,
    surface_meshes,
)
from worldblox.survey import prepare_survey


def evaluate(base, candidate):
    manifest = json.loads((base / "manifest.json").read_bytes())
    sources = json.loads((base / "sources.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    scenery = pinned_scenery(grid, Path(".cache"), sources["map"]["responses_sha256"])
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    scenes = [
        trimesh.load(folder / "campus.glb", force="scene", process=False)
        for folder in (base, candidate)
    ]
    batches = []
    for tile in grid.tiles():
        points = np.array(
            [
                (x, z)
                for rows in samples_by_material(scenery, tile, grid).values()
                for way, x, z in rows
                if way.kind == "steps"
            ]
        )
        if not len(points):
            continue
        predictions = [
            surface_heights(
                surface_meshes(scene, tile.key, set())["ground"],
                points - origin[[0, 2]],
            )
            + origin[1]
            for scene in scenes
        ]
        batches.append(
            np.column_stack([*predictions, survey.reference_ground(*points.T)])
        )
    measurements = np.vstack(batches)
    valid = measurements[np.isfinite(measurements).all(axis=1)]
    result = {"total": len(measurements)}
    for name, subset in [
        ("comparable", valid),
        ("changed_over_2cm", valid[np.abs(valid[:, 1] - valid[:, 0]) > 0.02]),
    ]:
        error = np.abs(subset[:, :2] - subset[:, 2:])
        result[name] = {
            "count": len(subset),
            "median_absolute_error_m": np.median(error, axis=0).tolist()
            if len(subset)
            else None,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.base, args.candidate), indent=2))
