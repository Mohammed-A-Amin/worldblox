import importlib
from pathlib import Path

import numpy as np


def test_reference_sampling_holds_out_building_and_shared_sequence(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "research/berkeley/accuracy-pilot"
    monkeypatch.syspath_prepend(str(scripts))
    budget = importlib.import_module("reference_budget")
    examples = [
        dict(building="one", sequence="trip", label="classical_masonry"),
        dict(building="two", sequence="trip", label="classical_masonry"),
        dict(building="one", sequence="other", label="classical_masonry"),
        dict(building="three", sequence="independent", label="classical_masonry"),
        dict(building="three", sequence="new_view", label="classical_masonry"),
    ]
    pools = budget.reference_pools(examples, excluded=examples[0])
    assert [r["building"] for r in pools["classical_masonry"]] == ["three"]


def test_zero_budget_keeps_frozen_image_logits(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "research/berkeley/accuracy-pilot"
    monkeypatch.syspath_prepend(str(scripts))
    budget = importlib.import_module("reference_budget")
    example = dict(building="stone", embedding=np.array([1., 0.]))
    query = dict(logits={"classical_masonry": 3.}, embedding=np.array([1., 0.]))
    pools = {"classical_masonry": [example]}
    assert budget.prototype_scores(query, pools, 0, 42) == (query["logits"], {})
    scores, used = budget.prototype_scores(query, pools, 1, 42)
    assert scores["classical_masonry"] > 3
    assert used == {"classical_masonry": 1}


def test_catalog_deduplicates_geometry_and_requires_distinct_sources(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "research/berkeley/accuracy-pilot"
    monkeypatch.syspath_prepend(str(scripts))
    library = importlib.import_module("campus_catalog")
    evidence = [dict(split="development",review="verified",family=family,building=f"{family}:{i}")
                for family in ("classical_masonry","concrete_fins","modern_grid","street_retail")
                for i in range(3)]
    variants = library.catalog(evidence)["layouts"]
    shapes = {library.geometry_signature(r["family"],tuple(
        r[k] for k in ("width","height","pitch","rhythm","depth"))) for r in variants}
    assert len(shapes) == len(variants) == 1000
    assert library.eligible_families([evidence[0]]*3) == {}
