"""Plan a fixed-size, uniformly random audit of a frozen generator's unqueued features."""

import json
from fractions import Fraction
from math import comb
from pathlib import Path


def upper_count(population, inspected, observed, alpha=Fraction(1, 20)):
    """Maximum total defect count consistent with the sample in an exact one-sided test."""
    if not 0 <= observed <= inspected <= population or not 0 < alpha < 1:
        raise ValueError(
            "Invalid finite population, sample, count, or confidence level"
        )
    denominator = comb(population, inspected)

    def consistent(defects):
        lo = max(0, inspected - (population - defects))
        hi = min(observed, defects)
        tail = sum(
            comb(defects, i) * comb(population - defects, inspected - i)
            for i in range(lo, hi + 1)
        )
        return tail * alpha.denominator >= denominator * alpha.numerator

    lo, hi = observed, population - inspected + observed
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if consistent(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def planned_sample(population, allowed_fraction, discoveries):
    """Minimum fixed audit size to meet the target if at most this many defects are found."""
    allowed = population * allowed_fraction.numerator // allowed_fraction.denominator
    if discoveries > allowed:
        return None
    lo, hi = discoveries, population
    while lo < hi:
        n = (lo + hi) // 2
        if upper_count(population, n, discoveries) <= allowed:
            hi = n
        else:
            lo = n + 1
    return lo


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    source = json.loads((root / "results.json").read_text())
    group = source["evaluation_at_budget"]
    remaining = group["features"] - group["routed_total"]
    missing = group["unrouted_unknown"]
    errors = group["missed_known_failures"]
    print(
        json.dumps(
            {
                "assembly_sha256": source["assembly_sha256"],
                "outside_priority_queue": remaining,
                "known_proxy_discrepancies": errors,
                "unknown": missing,
                "known_passes": remaining - missing - errors,
                "possible_number_with_discrepancies_without_any_more_observations": [
                    errors,
                    errors + missing,
                ],
                "planned_fixed_audits_of_full_outside_queue_with_new_adjudication": [
                    {
                        "target_fraction": float(target),
                        "max_findings_in_sample": findings,
                        "required_random_audits": planned_sample(
                            remaining, target, findings
                        ),
                    }
                    for target in (Fraction(1, 10), Fraction(1, 20), Fraction(1, 50))
                    for findings in (0, 1, 2)
                ],
                "confidence": 0.95,
                "interpretation": "Planning examples for a new frozen output and a competent independent adjudicator. No audit was performed. The unit is a feature satisfying a predeclared failure criterion. Date conflicts require adjudication. Budget is fixed before inspecting results.",
            },
            indent=2,
        )
    )
