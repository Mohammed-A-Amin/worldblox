# Prioritizing roof inspections with construction data

A cheap score can help decide which exported roofs an agent should inspect first. This Berkeley diagnostic ranks a generated roof by its **relief**, the distance between its lowest and highest emitted roof elevations. On the eastern evaluation area, the first 45 of 179 features contained 11 of the 13 independently measured large discrepancies. A uniformly random selection of 45 would contain 3.27 on average. The two missed features had 2.68 m and 18.62 m discrepancies, so this score alone cannot certify buildings outside the queue.

## What was measured

A large discrepancy means a building's 90th-percentile absolute roof-height error exceeded 2 m against the earlier airborne flight on at least 20 screened sites. The existing grader excludes roof edges and likely vegetation and locally aligns the surveys. Seasonal canopy, real change between acquisitions and remaining registration error can still affect the reference. The 2 m threshold and 25% review budget are illustrative engineering settings. Facades, materials, ground, and walkways need separate measures.

All 400 feature IDs are accounted for. The full extents of each OSM parent assign 166 features to western development, 179 to eastern evaluation, and 54 to a geographic buffer. The western area ends at 45% of the regional width and the eastern area begins at 55%, a separation of at least 156 m. The South Hall specialist replacement is excluded because the base manifest describes its earlier shell. The historical Berkeley benchmark had already been inspected in previous experiments. These results are retrospective and do not establish transfer to a new city.

On development buildings, we compared three rankings available during compilation: high roof relief, low primary roof sample count per square metre of mapped footprint, and an equally weighted combination of their development percentiles. At the 25% budget, relief found 14 of the 19 known discrepancies. Sparsity found seven, and their mean found 11. We froze the development winner, using stable feature IDs only to break ties. The queue includes buildings without independent observations. Reference-flight availability, errors, building names and geographic location do not enter the risk score.

| Eastern evaluation | Fixed 25% feature budget | Threshold chosen for ≥90% known recall in the west |
| --- | ---: | ---: |
| Features routed | 45 / 179 | 115 / 179 |
| Known discrepancies caught | 11 / 13 | 12 / 13 |
| Chance expectation at equal workload | 3.27 | 8.35 |
| Precision among routed features with adequate measurements | 11 / 41 | 12 / 89 |
| Unmeasured features outside the queue | 59 | 37 |
| Known discrepancies outside the queue | 2 | 1 |

In total 116 eastern features had enough independent probes and 63 were unmeasured or sparse. The conservative development cutoff corresponds to roughly 6.31 m of relief. Coverage and error rates above are not neighborhood-wide sign-off. These are potential inspections; this experiment did not dispatch an agent, fix geometry, or measure human or agent time saved.

For the next benchmark, keep a random audit of automatically accepted features, log repair and verification cost separately, and repeat on previously unused regions with independent observations. A recurring failure should prompt a shared generator correction before a one-building edit.

### How much independent auditing is enough?

On the recorded release, 134 features fell outside the 45-feature queue. Two were known discrepancies, 73 met the measured criterion and 59 lacked an adequate reference. The resulting count of possible discrepancies spans 2 through 61. Counting only measured passes would conceal the data gap.

For a new frozen output with 134 features outside the queue, fix the failure definition and the audit budget before inspecting a sample drawn uniformly without replacement. If all 46 randomly selected features can be independently assessed and zero fail, the exact one-sided 95% upper confidence bound is six failures among 134, below 5%. An audit designed in advance to tolerate one finding requires 69 observations for the same target. Count inconclusive references separately and withhold the claim if any selected case cannot be adjudicated. Record each draw and capture date. This is an audit design, and the 46 inspections have not been performed. [Planner and exact inversion](audit_budget.py) · [Recorded budgets](audit-budget.json) · [Wang on finite-population confidence intervals](https://corescholar.libraries.wright.edu/math/299/)

## Reproduce

From the repository root, run the standard-library-only script against the existing full-campus review and its construction manifest.

```sh
python3 research/berkeley/refinement-routing/evaluate.py --output /tmp/worldblox-roof-routing.json
cmp /tmp/worldblox-roof-routing.json research/berkeley/refinement-routing/results.json
```

The [receipt](results.json) includes source hashes, both operating points, per-feature assignments, and all input signal values and errors used in the diagnostic. [Original campus grade](../regional-review.json)
