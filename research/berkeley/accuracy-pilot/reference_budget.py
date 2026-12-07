"""Estimate the number of distinct photo reference buildings needed per facade family."""

from collections import defaultdict
import hashlib

import numpy as np

from campus_catalog import classify


SEEDS = tuple(range(64))
MACRO_TOLERANCE = .05
FAMILY_TOLERANCE = .10
REQUIRED_REPEAT_FRACTION = .90


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)),1e-12)


def reference_pools(development, excluded=None):
    pools = defaultdict(list)
    seen = set()
    for example in development:
        if excluded and (example["building"] == excluded["building"] or (
                example.get("sequence") and example["sequence"] == excluded.get("sequence"))):
            continue
        if example["building"] in seen:
            continue
        seen.add(example["building"])
        pools[example["label"]].append(example)
    return pools


def prototype_scores(query, pools, budget, seed):
    """Blend frozen prompt logits with normalized means of distinct reference buildings."""
    logits = query["logits"].copy()
    used = {}
    for label, pool in pools.items():
        ordered = sorted(pool,key=lambda row: hashlib.sha256(
            f"{seed}:{label}:{row['building']}".encode()).digest())
        chosen = ordered if budget is None else ordered[:budget]
        if not chosen:
            continue
        center = unit(np.mean([row["embedding"] for row in chosen], axis=0))
        logits[label] = .5*logits[label]+.5*(18*float(query["embedding"]@center)-8)
        used[label] = len(chosen)
    return logits, used


def predictions(queries, development, budget, seed, *, leave_out):
    shared = reference_pools(development)
    answers = []
    for query in queries:
        pools = reference_pools(development,query) if leave_out else shared
        scores, counts = prototype_scores(query,pools,budget,seed)
        answers.append(dict(building=query["building"],label=query["label"],
                            predicted=classify(*query["map_args"],scores)["family"],
                            examples_by_family=counts))
    return answers


def balanced_accuracy(answers):
    groups = defaultdict(list)
    for row in answers:
        groups[row["label"]].append(row["label"] == row["predicted"])
    rates = {label:float(np.mean(group)) for label,group in groups.items()}
    return (float(np.mean(list(rates.values()))) if rates else None), rates


def tune(development):
    example_counts = {label:len(rows) for label,rows in reference_pools(development).items()}
    queries = [row for row in development if example_counts[row["label"]] >= 2]
    if not queries:
        return dict(chosen=None, table=[], reason="no family with two verified development crops",
                    examples_by_family=example_counts)
    full_answers = predictions(queries,development,None,0,leave_out=True)
    baseline, base_rates = balanced_accuracy(full_answers)
    table = []
    for budget in range(max(example_counts.values())):
        repeat_scores, retained = [], []
        support = defaultdict(set)
        for seed in SEEDS:
            answers=predictions(queries,development,budget,seed,leave_out=True)
            score,rates=balanced_accuracy(answers)
            repeat_scores.append(score)
            retained.append(score >= baseline-MACRO_TOLERANCE and all(
                value >= base_rates[label]-FAMILY_TOLERANCE for label,value in rates.items()))
            for row in answers:
                for label in example_counts:
                    support[label].add(row["examples_by_family"].get(label,0))
        table.append(dict(examples_per_family_cap=budget,mean_macro_accuracy=float(np.mean(repeat_scores)),
                          p10_macro_accuracy=float(np.quantile(repeat_scores,.1)),
                          retained_fraction=float(np.mean(retained)),
                          actual_possible_counts={k:sorted(v) for k,v in support.items()}))
    supported=next((row["examples_per_family_cap"] for row in table
                    if row["retained_fraction"]>=REQUIRED_REPEAT_FRACTION),None)
    return dict(chosen=supported, table=table, development_examples=len(development),
                scored_development_buildings=len(queries),
                examples_by_family=example_counts, full_macro_accuracy=baseline,
                full_accuracy_by_family=base_rates, full_development_predictions=full_answers,
                macro_tolerance=MACRO_TOLERANCE, family_tolerance=FAMILY_TOLERANCE,
                repeat_fraction=REQUIRED_REPEAT_FRACTION, seeds=len(SEEDS),
                rule="Leave one building and any shared sequence out. Select the smallest cap that preserves full-example accuracy.")
