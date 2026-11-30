"""Run a budgeted three-round roof policy search on a fixed Berkeley development split."""

import argparse
import asyncio
import hashlib
import json
import os
from urllib.request import Request, urlopen
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from openevolve.config import DatabaseConfig, LLMModelConfig
from dotenv import dotenv_values
from openevolve.database import Program, ProgramDatabase
from openevolve.llm.codex_app_server import CodexAppServerLLM

from openevolve.llm.openai import OpenAILLM

from .buildings import DEFAULT_POLICY
from .experiment import prepare_cases, evaluate_policy
from .export import write_json
from .grid import Grid
from .mapdata import load_map
from .policy import FEATURES, LIMITS, program_of, read_program
from .survey import prepare_survey

ROLES = (
    "preserve steep roof planes",
    "suppress overhanging foliage",
    "protect small sparse roofs",
    "recover roof edges and discontinuities",
    "reduce the largest residuals",
    "test a conservative alternative",
)
SYSTEM = """You improve a real roof reconstruction program. Return exactly one JSON object and no code fences.
Schema: {"base":{"neighbors":4,"distance_power":1.5,"plane_blend":0.0,"canopy_threshold":0.72,"outlier_m":5.0},
"rules":[{"feature":"sample_count","above":200,"use":{"plane_blend":0.5}}]}.
Use 0 to 2 rules. Only the first matching rule overrides the base parameters. Branch on sample_count,
height_spread (90th minus 10th percentile roof elevations, metres) or canopy_fraction (fraction NDVI > 0.35).
neighbors is an integer 2..24; distance_power 0.3..4; plane_blend 0..1; canopy_threshold 0.1..1;
outlier_m 0.5..15. The algorithm fits roof heights to laser points. It rejects vegetation by NDVI,
rejects returns too far from the local median, and blends inverse-distance interpolation with a local planar fit.
Higher combined_score rewards lower per-building median and p90 vertical error and penalizes missing coverage.
All candidates use the same count of triangles. Propose a distinct simple rule with plausible improvement.
No place names or IDs are available. Do not call any tools."""


def extract_reply(response):
    start, end = response.find("{"), response.rfind("}")
    if start < 0 or end < start:
        raise ValueError("No JSON program returned")
    raw = json.loads(response[start : end + 1])
    if not isinstance(raw, dict) or not {"base", "rules"} <= raw.keys():
        raise ValueError("Missing program body")
    return raw


def random_program(rng, index):
    def draw(k):
        low, high = LIMITS[k]
        return (
            int(rng.integers(low, high + 1))
            if k == "neighbors"
            else float(rng.uniform(low, high))
        )

    rules = []
    for _ in range(int(rng.integers(0, 3))):
        f = str(rng.choice(FEATURES))
        k = str(rng.choice(list(LIMITS)))
        lo, hi = {
            "sample_count": (15, 1500),
            "height_spread": (1, 20),
            "canopy_fraction": (0.03, 0.6),
        }[f]
        rules.append(
            {"feature": f, "above": float(rng.uniform(lo, hi)), "use": {k: draw(k)}}
        )
    return read_program(
        {"base": {k: draw(k) for k in LIMITS}, "rules": rules}, f"random-{index:02d}"
    )


def digest(program):
    data = program_of(program)
    data.pop("name")
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def openrouter_backend(model):
    key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(".env").get(
        "OPENROUTER_API_KEY"
    )
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY in your environment or local .env")
    # The service, including concurrent requests, must enforce the cumulative key limit.
    req = Request(
        "https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"}
    )
    with urlopen(req, timeout=15) as response:
        info = json.load(response)["data"]
    if (
        info.get("limit") is None
        or not 0 < info["limit"] <= 50
        or info.get("limit_reset") is not None
    ):
        raise ValueError(
            "The agent budget requires a non-resetting OpenRouter key capped at $50 or less"
        )
    return OpenAILLM(
        LLMModelConfig(
            name=model,
            api_key=key,
            api_base="https://openrouter.ai/api/v1",
            system_message="Return only the requested generator policy JSON.",
            max_tokens=900,
            temperature=0.7,
            timeout=100,
            retries=0,
            retry_delay=1,
        )
    )


async def run(args):
    grid = Grid()
    survey = prepare_survey(grid, args.cache / "worldblox")
    features, _, map_source = load_map(grid, args.cache / "osm")
    dev, locked = prepare_cases(features, survey)
    args.output.mkdir(parents=True, exist_ok=True)
    source = {
        "map": map_source["responses_sha256"],
        "survey": survey.provenance["primary_lidar"]["snapshot_manifest_sha256"],
    }
    split = {
        "development": [c.feature_id for c in dev],
        "locked": [c.feature_id for c in locked],
        "source_snapshot": source,
        "selection": "disjoint east/west whole footprints",
        "model": args.model,
        "seed": 180,
        "rounds": args.rounds,
        "backend": "OpenEvolve Codex app-server"
        if args.backend == "codex"
        else "OpenEvolve OpenRouter",
    }
    split_file = args.output / "split.json"
    if split_file.exists() and json.loads(split_file.read_text()) != json.loads(
        json.dumps(split)
    ):
        raise ValueError(
            "Existing run uses a different split, model, or input snapshot"
        )
    write_json(split_file, split)
    options = SimpleNamespace(
        name=args.model,
        timeout=120,
        retries=0,
        reasoning_effort="low",
        cwd=str(args.output.resolve()),
    )
    backend = (
        CodexAppServerLLM(options)
        if args.backend == "codex"
        else openrouter_backend(args.model)
    )
    db = ProgramDatabase(DatabaseConfig(num_islands=1, random_seed=180))
    history = []
    seen = {}

    def grade(policy, kind):
        ident = digest(policy)
        if ident not in seen:
            seen[ident] = evaluate_policy(dev, policy)
        metrics = seen[ident]
        row = {"policy": program_of(policy), "metrics": metrics, "family": kind}
        history.append(row)
        if kind in ("seed", "agent"):
            db.add(
                Program(
                    id=policy.name,
                    code=json.dumps(row["policy"], sort_keys=True),
                    language="json",
                    metrics={"combined_score": metrics["combined_score"]},
                ),
                iteration=len(history),
            )
        return row

    baseline = grade(DEFAULT_POLICY, "seed")
    rng = np.random.default_rng(180)
    for generation in range(args.rounds):
        parent = db.get_best_program()
        best = sorted(
            history, key=lambda r: r["metrics"]["combined_score"], reverse=True
        )
        summary = [
            {
                "policy": r["policy"],
                "score": round(r["metrics"]["combined_score"], 6),
                "p90_m": round(r["metrics"]["p90_abs_m"], 3),
            }
            for r in [r for r in best if r["family"] != "random"][:3]
        ]

        async def propose(index, role):
            name = f"r{generation + 1}-a{index + 1}"
            dest = args.output / (name + ".json")
            if dest.exists():
                return read_program(json.loads(dest.read_text()), name)
            prompt = (
                SYSTEM
                + "\nYour assignment: "
                + role
                + "\nParent: "
                + parent.code
                + "\nDevelopment results: "
                + json.dumps(summary)
            )
            for retry in range(2):
                try:
                    reply = await backend.generate(prompt)
                    policy = read_program(extract_reply(reply), name)
                    write_json(dest, program_of(policy))
                    return policy
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    RuntimeError,
                    TimeoutError,
                ) as exc:
                    if retry:
                        raise
                    prompt += (
                        "\nPrevious attempt failed: "
                        + str(exc)[:200]
                        + " Return valid JSON only."
                    )

        policies = await asyncio.gather(
            *(propose(i, role) for i, role in enumerate(ROLES))
        )
        for policy in policies:
            grade(policy, "agent")
        for i in range(len(policies)):
            grade(random_program(rng, generation * len(ROLES) + i), "random")
        write_json(args.output / "development.json", history)
        print(
            f"Round {generation + 1}: {len(policies)} agents returned. Best development score {db.get_best_program().metrics['combined_score']:.5f}",
            flush=True,
        )
    candidates = {}
    for family in ("agent", "random", "seed"):
        item = max(
            (r for r in history if r["family"] == family),
            key=lambda r: r["metrics"]["combined_score"],
        )
        candidates[family] = item
    # Random search is a control, not an unseen reference used to choose hyperparameters.
    winner = max(
        (candidates["agent"], baseline), key=lambda r: r["metrics"]["combined_score"]
    )
    write_json(args.output / "frozen_policy.json", winner["policy"])
    final = {
        family: evaluate_policy(locked, read_program(r["policy"]), detail=True)
        for family, r in candidates.items()
    }
    write_json(
        args.output / "results.json",
        {
            "candidate_count": len(history) - 1,
            "unique_programs": len(seen),
            "selected_on_development": winner,
            "best_per_family": candidates,
            "locked_scores": final,
            "release_policy": winner["policy"],
            "scope": "roof generation only; earlier-flight surface proxies may contain vegetation or changed buildings",
            "proposal_backend": args.backend,
        },
    )
    print("Frozen policy and held-out scores:", args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("build/experiment"))
    parser.add_argument("--model")
    parser.add_argument("--backend", choices=("codex", "openrouter"), default="codex")
    parser.add_argument("--rounds", type=int, choices=range(1, 4), default=3)
    args = parser.parse_args()
    args.model = args.model or (
        "gpt-6.2-sol" if args.backend == "codex" else "qwen/qwen3-coder"
    )
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
