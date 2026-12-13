"""Validate the saved records and score the two SF building-use cohorts. Python 3."""
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
USES = ("housing", "retail", "employment", "service")
OPTIONS = set(USES) | {"abstain"}
MODEL = "jev-1.14.0"
QUESTIONS = {
    "original": "6053ce372df880b69989de57b705c169884e5c05ae9c202fe0ea84eaf6f8ada5",
    "revised": "f4d14602560400727f3f17e39db8023af6c1544dda3e963e8c3aa1c8d10afad7",
    "placement": "2b01b22443f8c22c57d5113f67d1028297bac80f62656e18f7737499c4e92269",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(rows):
    by_id = {}
    for row in rows:
        case = row["case_id"]
        require(re.fullmatch("[0-9a-f]{64}", case) and case not in by_id, f"Invalid or duplicate ID: {case}")
        by_id[case] = row
    return by_id


def records(path):
    return indexed(json.loads(line) for line in path.read_text().splitlines())


def unit(x):
    return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1


def read_choices(path, ids):
    rows = records(path)
    require(rows.keys() == ids, f"Case set mismatch in {path}")
    choices = {}
    for case, row in rows.items():
        response = row["response"]
        require(set(row) == {"case_id", "response"} and response["model"] == MODEL, case)
        require(set(response["answers"]) == {"building_use"}, case)
        ans = response["answers"]["building_use"]
        choice, probs = ans["choice"], ans["probabilities"]
        require(ans["type"] == "choice" and choice in OPTIONS, case)
        require(set(probs) == OPTIONS and all(unit(p) for p in probs.values()), case)
        require(unit(ans["confidence"]), case)
        require(math.isclose(sum(probs.values()), 1, rel_tol=0, abs_tol=1e-5), case)
        require(probs[choice] == max(probs.values()), case)
        choices[case] = choice
    return choices


def check_question_routing(paths):
    token_counts = {}
    for variant, path in paths.items():
        token_counts[variant] = {
            i: row["response"]["usage"]["input_tokens"] for i, row in records(path).items()
        }
    cases = set(next(iter(token_counts.values())))
    require(all(set(by_case) == cases for by_case in token_counts.values()), "Question case sets differ")
    for case in cases:
        counts = [by_case[case] for by_case in token_counts.values()]
        require(all(type(n) is int and n > 0 for n in counts), "Unexpected input token count")
        require(len(set(counts)) == len(counts), f"Indistinguishable input token counts on {case}")


def counts(ids, ref, choices):
    ok = sum(choices[i] == ref[i]["reference_class"] for i in ids)
    abstain = sum(choices[i] == "abstain" for i in ids)
    return {"n": len(ids), "correct": ok, "wrong": len(ids) - ok - abstain, "abstain": abstain}


def paired(ref, prior, candidate):
    changes = Counter((prior[i] == row["reference_class"], candidate[i] == row["reference_class"])
                      for i, row in ref.items())
    gain, loss = changes[False, True], changes[True, False]
    return {"both_correct": changes[True, True], "comparison_only_correct": loss,
            "candidate_only_correct": gain, "neither_correct": changes[False, False],
            "difference_percentage_points": round(100 * (gain - loss) / len(ref), 4)}


def cohort(name, expected):
    src = ROOT / name
    manifest = json.loads((src / "manifest.json").read_text())
    for f, digest in manifest["output_sha256"].items():
        require(sha256((src / f).read_bytes()).hexdigest() == digest, f"Frozen file digest mismatch: {name}/{f}")
    inputs = records(src / "blinded-inputs.jsonl")
    with (src / "reference-and-baseline.csv").open(newline="") as fin:
        ref = indexed(csv.DictReader(fin))
    require(len(ref) == expected and ref.keys() == inputs.keys(), f"{name}: wrong case set")
    require(all(r["reference_class"] in USES and r["baseline_class"] in OPTIONS for r in ref.values()), name)
    rules = {i: r["baseline_class"] for i, r in ref.items()}
    methods = {"fixed_rules": rules, "constant_housing": {i: "housing" for i in ref}}
    response_paths = {v: src / f"{v}-responses.jsonl" for v in QUESTIONS}
    check_question_routing(response_paths)
    for version, path in response_paths.items():
        methods[version] = read_choices(path, ref.keys())
    summaries = {}
    for method, choices in methods.items():
        s = counts(ref, ref, choices)
        n, ok, answered = s["n"], s["correct"], s["n"] - s["abstain"]
        by_class = {}
        for label in USES:
            ids = [i for i, row in ref.items() if row["reference_class"] == label]
            by_class[label] = counts(ids, ref, choices)
        s.update({"agreement_all": round(ok/n, 6), "coverage": round(answered/n, 6),
                  "agreement_answered": round(ok/answered, 6) if answered else None,
                  "by_reference_class": by_class, "paired_vs_fixed_rules": paired(ref, rules, choices),
                  "paired_vs_constant_housing": paired(ref, methods["constant_housing"], choices)})
        summaries[method] = s
    return {"buildings": expected, "reference_counts": {k:v["n"] for k,v in summaries["fixed_rules"]["by_reference_class"].items()},
            "methods": summaries, "question_comparisons": {
                "revised_vs_original": paired(ref, methods["original"], methods["revised"]),
                "placement_vs_revised": paired(ref, methods["revised"], methods["placement"]),
                "placement_vs_original": paired(ref, methods["original"], methods["placement"])}}


def main():
    for version, digest in QUESTIONS.items():
        p = ROOT / "questions" / f"{version}.json"
        require(sha256(p.read_bytes()).hexdigest() == digest, f"Question file digest mismatch: {version}")
        q = json.loads(p.read_text())["building_use"]
        require(q["type"] == "choice" and set(q["criteria"]) == OPTIONS, f"Unexpected question: {version}")
    require(records(ROOT / "pilot/blinded-inputs.jsonl").keys().isdisjoint(records(ROOT / "holdout/blinded-inputs.jsonl")),
            "Case ID overlap")
    return {"model": MODEL, "metric": "Unweighted agreement with the municipal parcel-use reference; all cases in denominator.",
            "question_file_sha256": QUESTIONS, "pilot": cohort("pilot", 32), "holdout": cohort("holdout", 16)}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
