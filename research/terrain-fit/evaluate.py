"""Compare fixed-mesh terrain fits on Berkeley and a previously unused Dutch ground test."""

import argparse
import hashlib
import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import map_coordinates

from worldblox.export import write_json
from worldblox.grid import TILE_METERS, Grid, Tile
from worldblox.survey import _fill_ground, prepare_survey
from worldblox.terrain import TerrainFaces, ground_grid
from worldblox.terrain_fit import fit_posts, raster_centers

BENCH_PATH = (
    Path(__file__).resolve().parents[1]
    / "berkeley/ground-roof-evaluation/compare_terrain.py"
)
SPEC = importlib.util.spec_from_file_location("terrain_benchmark", BENCH_PATH)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)
LABELS = ("released", "least_squares", "huber")


def summary(residual):
    error = np.abs(residual)
    return {
        "samples": len(error),
        "median_m": np.median(error),
        "p90_m": np.percentile(error, 90),
        "p99_m": np.percentile(error, 99),
        "above_20cm": np.count_nonzero(error > 0.2),
        "signed_median_m": np.median(residual),
    }


def compare(tiles, observations, survey, spacing, origin):
    groups = {}
    tile_metrics = []
    for tile, sample in zip(tiles, observations, strict=True):
        _, _, base = ground_grid(tile.bounds, survey)
        xy = raster_centers(tile.bounds, spacing, np.asarray(origin))
        measured = survey.observed_ground(xy[:, 0], xy[:, 1])
        variants = [
            base,
            *(
                fit_posts(tile.bounds, base, xy, measured, robust=robust)
                for robust in (False, True)
            ),
        ]
        zone = "west" if tile.col < 5 else ("buffer" if tile.col == 5 else "east")
        row = {
            "tile": tile.key,
            "measured_training_cells": np.isfinite(measured).sum(),
            "reference_samples": len(sample),
            "closed_faces": 4 * (base.size - 1),
        }
        if len(sample):
            for label, posts in zip(LABELS, variants, strict=True):
                for edge in (0, -1):
                    assert np.array_equal(
                        base[edge, :], posts[edge, :]
                    ) and np.array_equal(base[:, edge], posts[:, edge])
                errors = (
                    TerrainFaces(tile.bounds, posts.astype("float32")).height(
                        sample[:, :2]
                    )
                    - sample[:, 2]
                )
                for group in ("all", zone):
                    groups.setdefault(group, {}).setdefault(label, []).append(errors)
                row[label] = summary(errors)
        tile_metrics.append(row)
    metrics = {
        g: {k: summary(np.concatenate(v)) for k, v in group.items()}
        for g, group in groups.items()
    }
    return {
        "metrics": metrics,
        "tiles": tile_metrics,
        "closed_faces": sum(t["closed_faces"] for t in tile_metrics),
    }


def berkeley(cache):
    grid = Grid()
    survey = prepare_survey(grid, cache)
    points, nodes = benchmark.ground_returns(
        cache, grid, benchmark.stable_cells(survey)
    )
    cols, rows = (points[:, :2] // grid.tile_size).astype(int).T
    tiles = list(grid.tiles())
    by_tile = (points[(cols == t.col) & (rows == t.row)] for t in tiles)
    result = compare(tiles, by_tile, survey, 1.0, (0.5, 0.5))
    return {
        **result,
        "checked_laz_nodes": nodes,
        "unique_reference_cells": len(np.unique(points[:, 3])),
        "source_hashes": {
            key: survey.provenance[key]["snapshot_manifest_sha256"]
            for key in ("primary_lidar", "evaluation_only_lidar")
        },
    }


# Whole-sheet downloads allow exact replay after a service release changes.
AHN = {
    "ahn5.tif": "https://basisdata.nl/hwh-ahn/AHN5/02a_DTM_50cm/2023_M_37HN1.TIF",
    "ahn4.zip": "https://basisdata.nl/hwh-ahn/ahn4/02a_DTM_0.5m/M_37HN1.zip",
}


def read_patch(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            (name,) = [n for n in archive.namelist() if n.lower().endswith(".tif")]
        uri = f"zip://{path.resolve()}!{name}"
    else:
        uri = path
    with rasterio.open(uri) as dataset:
        # 16 m padding around the frozen 3 x 3 tile sample.
        window = from_bounds(90284, 435652, 90748, 436116, dataset.transform)
        affine = dataset.window_transform(window)
        assert dataset.crs.to_epsg() in (28992, 7415) and (affine.a, affine.e) == (
            0.5,
            -0.5,
        )
        assert (affine.c, affine.f) == (90284, 436116)
        return (
            dataset.read(1, window=window, masked=True).astype("float32").filled(np.nan)
        )


class DutchSurvey:
    def __init__(self, measured):
        self.measured = measured
        self.filled = _fill_ground(measured)

    def _sample(self, values, x, z, order):
        return map_coordinates(
            values, [(z + 16) / 0.5 - 0.5, (x + 16) / 0.5 - 0.5], order=order
        )

    def observed_ground(self, x, z):
        return self._sample(self.measured, x, z, 0)

    def ground(self, x, z):
        return self._sample(self.filled, x, z, 1)


def rotterdam(folder):
    primary, reference = [read_patch(folder / name) for name in AHN]
    survey = DutchSurvey(primary)
    tiles, samples, totals = [], [], []
    for row in range(3):
        for col in range(3):
            bounds = tuple(TILE_METERS * v for v in (col, row, col + 1, row + 1))
            tiles.append(Tile(col, row, bounds))
            xy = raster_centers(bounds, 0.5, np.array([0.25, 0.25]))
            x, z = xy.T
            h = survey._sample(reference, x, z, 0)
            direct = np.isfinite(h) & np.isfinite(survey.observed_ground(x, z))
            samples.append(np.column_stack((xy[direct], h[direct])))
            totals.append(len(x))
    result = compare(tiles, samples, survey, 0.5, (0.25, 0.25))
    result["metrics"].pop(
        "west"
    )  # Berkeley development zones do not apply to this city.
    sources = {}
    for name, url in AHN.items():
        with (folder / name).open("rb") as f:
            sources[name] = {
                "url": url,
                "sha256": hashlib.file_digest(f, "sha256").hexdigest(),
            }
    return {
        **result,
        "region": "Rotterdam",
        "northwest_rd_m": [90300, 436100],
        "eligible_centers_before_direct_data_filter": sum(totals),
        "sources": sources,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("region", choices=["berkeley", "rotterdam"])
    parser.add_argument("--cache", type=Path, default=Path(".cache/worldblox"))
    parser.add_argument("--ahn", type=Path, default=Path("build/terrain-fit/ahn"))
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    write_json(
        a.output, berkeley(a.cache) if a.region == "berkeley" else rotterdam(a.ahn)
    )
