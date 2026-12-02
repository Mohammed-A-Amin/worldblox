"""Publish compact per-fold counts, preserving hashes of full local grades and metric assets."""

import argparse
from hashlib import sha256

from experiment import HERE, OUT, read, write_json


def receipt(path):
    return {"file": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def summarize(root, region, station):
    p = OUT / root / region
    depth = p / (station + "-grades.json")
    prefix = "" if station == "station2" else station + "-"
    beam = p / (prefix + "free-space-grades.json")
    grade = read(depth)
    rays = read(beam) if beam.exists() else None
    meta = read(p / "manifest.json")
    result = {
        "reference": grade["reference_station"],
        "depth_grade": receipt(depth),
        "depth_samples_sha256": grade["sample_arrays_sha256"],
        "manifest": receipt(p / "manifest.json"),
        "beam_grade": receipt(beam) if rays else None,
        "groups": {},
    }
    groups = {
        **grade["groups"],
        "all_patch_assignments": grade["all_patch_assignments"],
    }
    if rays:
        beams = {
            **rays["groups"],
            "all_patch_assignments": rays["all_patch_assignments"],
        }
    for group, d in groups.items():
        arms = {}
        for method, row in d["methods"].items():
            r = beams[group]["methods"].get(method) if rays else None
            arms[method] = {
                "cells": row["observed"],
                "covered": row["hit"],
                "within_5cm": row["correct_within_5cm"],
                "covered_mae_m": row["mae_m"],
                "covered_p90_m": row["p90_abs_m"],
                "triangles": d["triangles"][method],
                "recessed_within_5cm": row["subsets"]["recess_at_least_8cm"][
                    "correct_within_5cm"
                ],
                "recessed_observed": row["subsets"]["recess_at_least_8cm"]["observed"],
                "ray_count": r["positive_beams"] if r else None,
                "premature_8cm": r["premature_over_8cm"] if r else None,
                "mesh_sha256": meta["sha256"].get(method),
            }
        result["groups"][group] = arms
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--final", action="store_true")
    args = cli.parse_args()
    stages = (
        ("relief", "simplified", "filled", "final-surface")
        if args.final
        else ("relief", "simplified", "filled")
    )
    out = {}
    for root in stages:
        for region in ("courtyard", "facade"):
            for station in (
                ("station2", "station3")
                if args.final and region == "facade" and root == "final-surface"
                else ("station2",)
            ):
                out[f"{root}/{region}/{station}"] = summarize(root, region, station)
    write_json(HERE / "surface-grades.json", out)
