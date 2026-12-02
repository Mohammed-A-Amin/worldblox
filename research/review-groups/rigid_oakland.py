"""Replay Berkeley's frozen rigid-contact ground fit and clearance guard in Oakland."""

import argparse
import json
import sys
from pathlib import Path
from runpy import run_path

from worldblox.build import compile_region, load_policy
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map

RESEARCH = Path(__file__).resolve().parents[1]
METHOD = RESEARCH / "berkeley" / "circulation-refinement"
sys.path.insert(0, str(METHOD))
from assemble import assemble
from build_transfer import BOUNDS, survey_from_pair
from evaluate import evaluate


def build_pair(output):
    if output.exists():
        raise FileExistsError(f"Use a fresh directory: {output}")
    output.mkdir(parents=True)
    cache = Path(".cache")
    grid = Grid(BOUNDS)
    survey = survey_from_pair(
        grid,
        cache / "worldblox" / "survey",
        "CA_AlamedaCo_2_2021",
        "ARRA-CA_SanFranCoast_2010",
    )
    features, scenery, src = load_map(grid, cache / "osm")
    # The earlier frozen transfer uses exactly these sources. Reject changed map
    # imagery or survey snapshots rather than silently evaluating a new region.
    frozen = json.loads(
        Path("build/circulation-refinement/oakland/sources.json").read_text()
    )
    if frozen["map"] != src or frozen["survey"] != survey.provenance:
        raise ValueError("Oakland source data differ from the initial transfer build")
    base, rigid = output / "original", output / "rigid"
    inputs = grid, survey, features, scenery, src
    compile_region(*inputs, base, load_policy(None), fit_ground=False)
    compile_region(*inputs, rigid, load_policy(None), fit_ground_preserve_routes=True)
    measurements = output / "guard-measurements.json"
    tops = output / "tops"
    write_json(measurements, evaluate(rigid, cache, tops))
    full = output / "guarded-campus.glb"
    write_json(full.with_suffix(".json"), assemble(rigid, tops, measurements, full))
    walk = run_path(str(RESEARCH / "terrain-fit" / "joint_walk.py"))["walk"]
    write_json(
        output / "rigid-final-walk.json", walk(base, base / "campus.glb", full, cache)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    build_pair(a.output)
