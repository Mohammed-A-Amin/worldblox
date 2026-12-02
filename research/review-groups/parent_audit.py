"""Audit train/test overlap at mapped whole-building level after part resolution."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def audit(region, cache):
    root = Path(__file__).resolve().parents[1] / "berkeley"
    info = json.loads((region / "manifest.json").read_bytes())
    _, _, src = load_map(Grid(info["bounds_wsen"], info["tile_size_m"]), cache / "osm")
    if (
        src["responses_sha256"]
        != json.loads((region / "sources.json").read_bytes())["map"]["responses_sha256"]
    ):
        raise ValueError("Changed footprint snapshot")
    groups = defaultdict(list)
    geom = src["building_parent_ids"]
    for row in info["features"]:
        i = row["id"]
        groups[geom.get(i, i)].append(i)
    zones = {
        r["id"]: r["split"]
        for r in json.loads((root / "refinement-routing/results.json").read_bytes())[
            "features"
        ]
    }
    cross = {
        p: parts for p, parts in groups.items() if len({zones[i] for i in parts}) > 1
    }
    leakage = [
        p
        for p, parts in cross.items()
        if {"development", "evaluation"} <= {zones[i] for i in parts}
    ]
    split = json.loads((root / "split.json").read_bytes())
    dev, hold = (
        {geom.get(i, i) for i in split[key]} for key in ("development", "locked")
    )
    labels = json.loads((root / "roofer/learning.json").read_bytes())["experiments"][
        "diverse"
    ]["8"]["labels"]
    return {
        "features": len(info["features"]),
        "parents": len(groups),
        "multi_feature_parents": {
            p: sorted(v) for p, v in groups.items() if len(v) > 1
        },
        "groups_straddling_geographical_partitions": cross,
        "west_to_east_parent_leakage": leakage,
        "named_17_11_shared_parents": sorted(dev & hold),
        "distinct_parents_of_eight_examples": len({geom.get(i, i) for i in labels}),
        "sources": src["responses_sha256"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("region", type=Path)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    write_json(a.output, audit(a.region, a.cache))
