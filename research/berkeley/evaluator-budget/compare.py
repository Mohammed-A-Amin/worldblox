"""Replay exhaustive and staged validation on frozen generator proposals."""

import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from worldblox.experiment import evaluate_policy, prepare_cases
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.policy import read_program
from worldblox.survey import prepare_survey

HERE = Path(__file__).resolve().parent


def diversity_order(cases, areas):
    descriptors = []
    for c in cases:
        s = c.building.samples
        h = s.surface[c.train_mask] - s.ground[c.train_mask]
        descriptors.append(
            [
                np.log(areas[c.feature_id]),
                np.ptp(np.quantile(h, [0.1, 0.9])),
                (s.ndvi[c.train_mask] > 0.28).mean(),
            ]
        )
    ranked = (rankdata(np.asarray(descriptors), axis=0) - 1) / (len(cases) - 1)
    distance = np.linalg.norm(ranked - 0.5, axis=1)
    chosen = [min(range(len(cases)), key=lambda i: (distance[i], cases[i].feature_id))]
    while len(chosen) < len(cases):
        remaining = set(range(len(cases))) - set(chosen)
        i = min(
            remaining,
            key=lambda j: (
                -np.min(np.linalg.norm(ranked[chosen] - ranked[j], axis=1)),
                cases[j].feature_id,
            ),
        )
        chosen.append(i)
    return [cases[i].feature_id for i in chosen]


def score(records):
    n = sum(r["samples"] for r in records)
    coverage = sum(round(r["coverage"] * r["samples"]) for r in records) / n
    loss = np.mean(
        [
            r["median_abs_m"] + 0.35 * r["p90_abs_m"]
            if r["median_abs_m"] is not None
            else 100
            for r in records
        ]
    )
    return float(coverage / (1 + loss))


def rank_programs(candidates, subjects, observe):
    values = {
        name: score([observe(name, ident) for ident in subjects]) for name in candidates
    }
    return sorted(candidates, key=lambda name: (-values[name], name)), values


def race(names, order, observe):
    active = list(names)
    history = []
    for n in (4, 9, 17):
        ranked, values = rank_programs(active, order[:n], observe)
        count = 1 if n == 17 else math.ceil(len(active) / 3)
        active = ranked[:count]
        history.append(
            {
                "subjects": n,
                "candidates_evaluated": len(ranked),
                "advanced": active,
                "scores": values,
            }
        )
    return active[0], history


def compare(cache, timings):
    start = perf_counter()
    grid = Grid()
    osms, _, sources = load_map(grid, cache / "osm")
    survey = prepare_survey(grid, cache / "worldblox")
    dev, east = prepare_cases(osms, survey)
    frozen = json.loads((HERE.parent / "split.json").read_text())
    if (
        sources["responses_sha256"] != frozen["source_snapshot"]["map"]
        or survey.provenance["primary_lidar"]["snapshot_manifest_sha256"]
        != frozen["source_snapshot"]["survey"]
        or [c.feature_id for c in dev] != frozen["development"]
        or [c.feature_id for c in east] != frozen["locked"]
    ):
        raise ValueError("The source snapshots and original data split must match")
    archive = json.loads((HERE.parent / "development.json").read_text())
    programs = {r["policy"]["name"]: read_program(r["policy"]) for r in archive}
    cases = {c.feature_id: c for c in dev}

    def evaluate(name, ident):
        return evaluate_policy([cases[ident]], programs[name], detail=True)[
            "per_building"
        ][0]

    order = diversity_order(dev, {i: p.area for i, p, _ in osms})
    timings["data_and_order_s"] = perf_counter() - start
    names = list(programs)
    started = perf_counter()
    early = lru_cache(maxsize=None)(evaluate)
    practical, rounds = race(names, order, early)
    timings["independent_staged_geometry_s"] = perf_counter() - started
    start = perf_counter()
    full = lru_cache(maxsize=None)(evaluate)
    _, scores = rank_programs(names, list(cases), full)
    timings["independent_exhaustive_geometry_s"] = perf_counter() - start
    diffs = [
        abs(scores[r["policy"]["name"]] - r["metrics"]["combined_score"])
        for r in archive
    ]
    if max(diffs) > 1e-8:
        raise ValueError(f"Replay drift from original full evaluator: {max(diffs)}")

    def condition(pool):
        best = min(pool, key=lambda k: (-scores[k], k))
        best_early, trace = race(pool, order, full)
        random = []
        for seed in range(8):
            shuffled = sorted(
                cases,
                key=lambda ident: hashlib.sha256(
                    f"{seed}/{ident}".encode()
                ).hexdigest(),
            )
            pick, _ = race(pool, shuffled, full)
            random.append(
                {
                    "seed": seed,
                    "winner": pick,
                    "full_score": scores[pick],
                    "development_regret": scores[best] - scores[pick],
                }
            )
        calls = sum(
            stage["candidates_evaluated"] * (stage["subjects"] - n)
            for stage, n in zip(trace, (0, 4, 9), strict=True)
        )
        return {
            "exhaustive_winner": best,
            "staged_winner": best_early,
            "full_winner_score": scores[best],
            "staged_winner_full_score": scores[best_early],
            "exhaustive_building_evaluations": len(pool) * len(cases),
            "staged_building_evaluations": calls,
            "rounds": trace,
            "hash_order_controls": random,
            "east_exhaustive_winner": evaluate_policy(
                east, programs[best], detail=True
            ),
            "east_staged_winner": evaluate_policy(
                east, programs[best_early], detail=True
            ),
        }

    pools = {
        "all_frozen_candidates": condition(names),
        "agent_plus_seed": condition(
            [r["policy"]["name"] for r in archive if r["family"] != "random"]
        ),
    }
    all_candidates = pools["all_frozen_candidates"]
    if (
        practical != all_candidates["staged_winner"]
        or rounds != all_candidates["rounds"]
        or early.cache_info().misses != all_candidates["staged_building_evaluations"]
        or full.cache_info().misses != all_candidates["exhaustive_building_evaluations"]
    ):
        raise ValueError("On-demand geometry and full-matrix replay disagree")
    return {
        "study": "Frozen program bank. Each candidate-building evaluation constructs, serializes and ray-tests a mesh.",
        "construction_only_diversity_order": order,
        "max_full_score_drift": max(diffs),
        "pools": pools,
        "per_candidate_building_evidence": {
            n: [full(n, i) for i in cases] for n in names
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--timing", type=Path, required=True)
    a = p.parse_args()
    elapsed = {}
    data = compare(a.cache, elapsed)
    write_json(a.output, data)
    write_json(a.timing, elapsed)
    print(
        {
            k: (
                v["exhaustive_winner"],
                v["staged_winner"],
                v["exhaustive_building_evaluations"],
                v["staged_building_evaluations"],
            )
            for k, v in data["pools"].items()
        }
    )
