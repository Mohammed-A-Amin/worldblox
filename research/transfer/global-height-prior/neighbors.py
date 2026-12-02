"""Use nearby mapped building heights with comparable footprint area as a regional prior."""

import argparse
import json
from pathlib import Path

import numpy as np
from trial import BUILD, CFG

from worldblox.build import compile_region
from worldblox.buildings import DEFAULT_POLICY, _meters
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def main(city):
    root = BUILD / (city + "-experimental")
    trial = json.loads((root / "trial.json").read_bytes())
    grid = Grid(CFG["evaluation"][city])
    survey = prepare_survey(grid, Path(".cache/worldblox"), source="global")
    features, scenery, src = load_map(grid, Path(".cache/osm"))
    examples = []
    for fid, p, t in features:
        if (
            "." in fid
            or t.get("building:part", "no") != "no"
            or not grid.polygon.covers(p)
        ):
            continue
        h = _meters(t.get("height"))
        if h is None:
            floors = _meters(t.get("building:levels"))
            h = 3.2 * floors if floors is not None else None
        if h is not None and 2 <= h <= 200:
            examples.append((p, h))
    estimates = {}
    inputs = []
    for fid, p, t in features:
        if fid in trial["predicted_height_m"]:
            near = sorted(
                (p.centroid.distance(q.centroid), h)
                for q, h in examples
                if 0.5 <= q.area / p.area <= 2
                and p.centroid.distance(q.centroid) <= 250
            )
            if len(near) >= 5:
                est = float(np.median([h for _, h in near[:7]]))
                t = {**t, "height": str(est)}
                estimates[fid] = est
        inputs.append((fid, p, t))
    output = BUILD / (city + "-neighbors")
    if output.exists():
        raise FileExistsError(output)
    src = {
        **src,
        "experimental_height_estimates": {
            "model": "nearby tagged OSM heights or floor-count estimates",
            "height_m_by_feature": estimates,
        },
    }
    compile_region(
        grid,
        survey,
        inputs,
        scenery,
        src,
        output,
        DEFAULT_POLICY,
        registered_facades=False,
    )
    write_json(
        output / "trial.json",
        {
            **trial,
            "predicted_height_m": estimates,
            "local_training_examples": len(examples),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("city", choices=CFG["evaluation"])
    main(parser.parse_args().city)
