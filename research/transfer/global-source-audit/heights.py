"""Evaluate a globally sourced height where the source map supplies no height or floors."""

import json
import sys
from pathlib import Path

import numpy as np
import shapely

from worldblox.buildings import build_building
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def main(directory):
    manifest = json.loads((directory / "berkeley-build/manifest.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"])
    global_survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
    reference = prepare_survey(grid, Path(".cache/worldblox"), source="alameda")
    features, _, _ = load_map(grid, Path(".cache/osm"))
    local = {fid: (geom, tags) for fid, geom, tags in features}
    rows = []
    for record in json.loads((directory / "berkeley.geojson").read_bytes())["features"]:
        props = record["properties"]
        sources = props["sources"]
        if not any(
            s["dataset"] == "Microsoft ML Buildings"
            and s["property"] == "/properties/height"
            for s in sources
        ):
            continue
        for src in sources:
            if src["dataset"] != "OpenStreetMap":
                continue
            fid = src["record_id"].split("@")[0]
            if fid not in local:
                continue
            geom, tags = local[fid]
            if (
                tags.get("height")
                or tags.get("building:levels")
                or not grid.polygon.covers(geom)
            ):
                continue
            w, n, e, s = geom.bounds
            x, z = np.meshgrid(np.arange(np.ceil(w), e, 2), np.arange(np.ceil(n), s, 2))
            interior = shapely.contains_xy(geom.buffer(-1), x, z)
            if not interior.any():
                continue
            x, z = x[interior], z[interior]
            relief = reference.reference_surface(x, z) - reference.reference_ground(
                x, z
            )
            relief = relief[np.isfinite(relief) & (relief > 2)]
            if len(relief) < 5:
                continue

            # The fallback takes its ground datum from the footprint perimeter.
            # Difference the two generated shells against a synthetic flat datum
            # to isolate height accuracy from global DSM terrain errors.
            class Flat:
                ground = staticmethod(lambda x, z: np.zeros(np.broadcast(x, z).shape))
                surface = global_survey.surface
                color = global_survey.color
                nir = global_survey.nir

            estimates = []
            for variant in (tags, {**tags, "height": str(props["height"])}):
                _, meta = build_building(geom, variant, Flat())
                estimates.append(meta["max_roof_elevation_m"])
            rows.append(
                {
                    "id": fid,
                    "aerial_median_relief_m": float(np.median(relief)),
                    "baseline_and_candidate_m": estimates,
                    "reference_sites": len(relief),
                }
            )
    errors = np.array(
        [
            np.abs(
                np.array(r["baseline_and_candidate_m"]) - r["aerial_median_relief_m"]
            )
            for r in rows
        ]
    )
    print(
        json.dumps(
            {
                "buildings": len(rows),
                "median_abs_m": np.median(errors, axis=0).tolist(),
                "more_accurate": int((errors[:, 1] < errors[:, 0]).sum()),
                "rows": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
