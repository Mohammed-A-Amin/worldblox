"""Test uniform risers against exported Berkeley treads and a separate surface survey."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.grid import Grid
from worldblox.street_review import pinned_scenery, surface_heights, surface_meshes
from worldblox.survey import prepare_survey


def evaluate(base, assembly):
    manifest = json.loads((base / "manifest.json").read_bytes())
    sources = json.loads((base / "sources.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    scenery = pinned_scenery(grid, Path(".cache"), sources["map"]["responses_sha256"])
    survey = prepare_survey(grid, Path(".cache/worldblox"))
    scene = trimesh.load(assembly, force="scene", process=False)
    counts = Counter()
    trials = []
    for tile in grid.tiles():
        nearby = [scenery.features[i] for i in scenery.index.query(tile.polygon)]
        flights = [
            f
            for f in nearby
            if f.kind == "steps"
            and tile.polygon.covers(f.geometry)
            and str(f.tags.get("step_count", "")).isdecimal()
            and 2 <= int(f.tags["step_count"]) <= 160
            and f.tags.get("incline") in ("up", "down")
        ]
        if not flights:
            continue
        surfaces = surface_meshes(scene, tile.key, {f.material for f in flights})
        for flight in flights:
            counts["eligible_whole_flights"] += 1
            n = int(flight.tags["step_count"])
            xy = shapely.get_coordinates(
                shapely.line_interpolate_point(
                    flight.centerline, (np.arange(n) + 0.5) / n, normalized=True
                )
            )
            actual = (
                surface_heights(surfaces.get(flight.material), xy - origin[[0, 2]])
                + origin[1]
            )
            expected = survey.ground(*xy.T) + 0.20
            # Coincident paths can mask a tread in the merged material geometry.
            if not np.all(np.isfinite(actual) & (np.abs(actual - expected) < 0.002)):
                counts["ambiguous_export"] += 1
                continue
            direction = 1 if flight.tags["incline"] == "up" else -1
            rises = np.diff(actual) * direction
            counts["reversed_interior_rises_over_2cm"] += int((rises < -0.02).sum())
            if rises.mean() <= 0:
                counts["endpoints_contradict_map"] += 1
                continue
            candidate = np.linspace(actual[0], actual[-1], n)
            reference = survey.reference_surface(*xy.T)
            ground = survey.reference_ground(*xy.T)
            usable = np.isfinite(reference + ground) & (abs(reference - ground) < 0.5)
            changed = usable & (abs(candidate - actual) > 0.02)
            trials.append(
                {
                    "id": flight.id,
                    "treads": n,
                    "run_m": flight.centerline.length,
                    "reversed_rises": int((rises < -0.02).sum()),
                    "changed_baseline_error_m": abs(
                        actual[changed] - reference[changed]
                    ).tolist(),
                    "changed_uniform_error_m": abs(
                        candidate[changed] - reference[changed]
                    ).tolist(),
                }
            )
    errors = [
        np.array([e for r in trials for e in r[k]])
        for k in ("changed_baseline_error_m", "changed_uniform_error_m")
    ]
    return {
        "counts": dict(counts),
        "accepted_for_comparison": len(trials),
        "changed_comparable_sites": len(errors[0]),
        "median_absolute_errors_m": [
            float(np.median(e)) if len(e) else None for e in errors
        ],
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("assembly", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.base, args.assembly), indent=2))
