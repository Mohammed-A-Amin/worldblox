"""Compile the small, geographically separate Oakland staircase transfer region."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from worldblox.build import compile_region, load_policy
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import Survey, _cached_scan, _photograph

# Oakland's Cleveland Cascade is a mapped staircase park on the east side of Lake Merritt.
BOUNDS = (-122.2510, 37.80565, -122.24815, 37.80715)


def survey_from_pair(grid, cache, primary, reference):
    ground, surface, current = _cached_scan(grid, cache, primary)
    ref_ground, ref_surface, prior = _cached_scan(grid, cache, reference)
    pixels, transform, aerial = _photograph(grid, cache)

    def manifest(info):
        return {k: v for k, v in info.items() if k != "raw_sha256"} | {
            "snapshot_manifest_sha256": hashlib.sha256(
                json.dumps(info["raw_sha256"], sort_keys=True).encode()
            ).hexdigest()
        }

    provenance = {
        "primary_lidar": manifest(current),
        "evaluation_only_lidar": manifest(prior),
        "naip": aerial,
        "observed_ground_comparison": {
            "both_flights_measured_cells": int(np.isfinite(ground - ref_ground).sum())
        },
    }
    return Survey(
        grid, ground, surface, ref_ground, ref_surface, pixels, transform, provenance
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Supply a new output directory")
    grid = Grid(BOUNDS)
    survey = survey_from_pair(
        grid,
        args.cache / "worldblox" / "survey",
        "CA_AlamedaCo_2_2021",
        "ARRA-CA_SanFranCoast_2010",
    )
    if not survey.provenance["observed_ground_comparison"][
        "both_flights_measured_cells"
    ]:
        raise ValueError("The scene has no co-observed ground for external checking")
    buildings, scenery, sources = load_map(grid, args.cache / "osm")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "scene"
        compile_region(
            grid,
            survey,
            buildings,
            scenery,
            sources,
            stage,
            load_policy(None),
            fit_ground=True,
        )
        stage.rename(args.output)
