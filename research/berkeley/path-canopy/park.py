"""Acquire the preregistered park and emit the ordinary compiler control for grading."""

import argparse
from pathlib import Path
from runpy import run_path

from worldblox.build import compile_region, load_policy
from worldblox.grid import Grid
from worldblox.mapdata import load_map

BOUNDS = (-122.2619, 37.8223, -122.2579, 37.8261)
MODEL = Path("build/path-canopy-mosswood")


def source(cache):
    grid = Grid(BOUNDS)
    adapter = run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "circulation-refinement/build_transfer.py"
        )
    )
    survey = adapter["survey_from_pair"](
        grid,
        cache / "worldblox/survey",
        "CA_AlamedaCo_2_2021",
        "USGS_LPC_CA_NoCAL_Wildfires_B5b_2018",
    )
    return grid, survey


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL)
    parser.add_argument("--over-paths", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    grid, survey = source(Path(".cache"))
    features, scenery, src = load_map(grid, Path(".cache/osm"))
    compile_region(
        grid,
        survey,
        features,
        scenery,
        src,
        args.output,
        load_policy(None),
        survey_canopy=True,
        canopy_over_paths=args.over_paths,
        fit_ground_preserve_routes=True,
    )
