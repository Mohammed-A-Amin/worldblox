"""Compile the Oakland transfer using the same geometry pass with Oakland's local survey."""

from pathlib import Path
from runpy import run_path
import json
import sys

from worldblox.build import compile_region, load_policy
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def compile_oakland(inventory, output):
    data = run_path(
        str(
            Path(__file__).resolve().parents[2]
            / "berkeley/circulation-refinement/build_transfer.py"
        )
    )
    g = Grid(data["BOUNDS"])
    flights = json.loads((inventory / "edges.json").read_bytes())["flights"]
    survey = data["survey_from_pair"](
        g,
        Path(".cache/worldblox/survey"),
        flights["primary_lidar"]["dataset"],
        flights["evaluation_only_lidar"]["dataset"],
    )
    b, sc, src = load_map(g, Path(".cache/osm"))
    if output.exists():
        raise ValueError("Choose a fresh output directory")
    compile_region(
        g,
        survey,
        b,
        sc,
        src,
        output,
        load_policy(None),
        registered_facades=False,
        wall_observations=inventory,
    )


if __name__ == "__main__":
    compile_oakland(*map(Path, sys.argv[1:]))
