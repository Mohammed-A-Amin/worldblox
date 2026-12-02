"""Compare the same covered independent flight returns for several corridor constraints."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from fit import candidates

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.terrain import TerrainFaces


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--assets", nargs="*", type=Path, default=[])
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location(
        "fit_bench", Path("research/terrain-fit/evaluate.py")
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    base = Path("build/berkeley-groundcover-canopy")
    fitted = Path("build/berkeley-fitted-terrain")
    grid = Grid()
    _, scenery, _ = load_map(grid, Path(".cache/osm"))
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    ms, count = candidates(grid, scenery, base)
    points, n = bench.benchmark.ground_returns(
        Path(".cache/worldblox"), grid, bench.benchmark.stable_cells(survey)
    )
    cols, rows = (points[:, :2] // grid.tile_size).astype(int).T
    errors = {}
    for tile in grid.tiles():
        obs = points[(cols == tile.col) & (rows == tile.row)]
        orig = np.load(base / "terrain" / (tile.key + ".npy"))
        hub = np.load(fitted / "terrain" / (tile.key + ".npy"))
        variants = {
            "original": orig,
            "unconstrained": hub,
            **{k: np.where(m[tile.bounds], orig, hub) for k, m in ms.items()},
            **{
                p.name: np.load(p / "terrain" / (tile.key + ".npy"))
                for p in args.assets
            },
        }
        if len(obs):
            for k, v in variants.items():
                d = TerrainFaces(tile.bounds, v).height(obs[:, :2]) - obs[:, 2]
                for z in (
                    "all",
                    "west" if tile.col < 5 else "buffer" if tile.col == 5 else "east",
                ):
                    errors.setdefault(z, {}).setdefault(k, []).append(d)
    write_json(
        args.output,
        {
            "ground_returns": len(points),
            "survey_nodes": n,
            "interior_vertex_count": sum(c["interior_posts"] for c in count),
            "locked_interior_vertices": {m: sum(c[m] for c in count) for m in ms},
            "metrics": {
                z: {
                    m: bench.summary(np.concatenate(chunk))
                    for m, chunk in methods.items()
                }
                for z, methods in errors.items()
            },
        },
    )


if __name__ == "__main__":
    main()
