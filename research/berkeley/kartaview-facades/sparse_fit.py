"""Reuse the campus COLMAP fitter with complete, disjoint preselected capture sessions."""

import argparse
import json
from pathlib import Path

from tools.reconstruct_views import reconstruct
from worldblox.export import write_json

HERE = Path(__file__).resolve().parent
CACHE = Path(".cache/kartaview-facades")


def inputs(feature):
    split = json.loads((HERE / "split.json").read_bytes())["sites"][feature]
    success = {
        r["id"]: r
        for r in json.loads((HERE / "retrieval.json").read_bytes())["photos"]
        if "sha256" in r
    }
    byrole = {
        role: [
            success[f["id"]]
            for g in split["groups"]
            if g["role"] == role
            for f in g["frames"]
            if f["id"] in success
        ]
        for role in ("construction_2018", "reserved_2019")
    }
    return byrole["construction_2018"], byrole["reserved_2019"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("feature")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    construction, reserved = inputs(args.feature)
    args.out.mkdir(parents=True, exist_ok=True)
    fp = args.out / "frozen_fit_packet.json"
    write_json(
        fp,
        {
            "feature_id": args.feature,
            "construction": construction,
            "reserved_for_future_review": reserved,
        },
    )
    reconstruct(fp, CACHE, args.out / "fit")
