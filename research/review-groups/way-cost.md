# How many individual walkway edits would reproduce the shared rule's gains?

**At least 57 distinct Berkeley stairways** would each need an edit under a model where an edit affects only its named OSM way. The frozen generator recovered the same 109 buried sample locations using two shared geometry rules and zero way-specific overrides. Applying both rules unchanged to Oakland recovered six sample locations on two distinct stairways. These are minimum target counts for matching the recovered set. They are different from the number of ways fully repaired.

## Which models and measurements

**Berkeley.** The starting model is the original campus with the detailed South Hall (`cf1dad8a…`). The final model (`dde9651e…`) fits terrain to the survey while preserving terrain facets touching fixed features, then refines terrain around stairs and bridges with a clearance guard. Both the original and final route-material triangle heights and terrain heights are ray-tested at identical horizontal positions. Every reported centerline count was checked against the recorded comparison of these exact two models.

**Oakland.** A fresh compiler run used the same Cleveland Cascade location, OSM snapshots, survey pair, default building policy and grid in both variants. The starting model (`139b43af…`) uses the unfitted ground. The final model (`6e9b7099…`) uses Berkeley's identical rigid-contact masks, fitting procedure, two corridor subdivisions and clearance limits. The two cities' independent LiDAR programs differ. The comparison below concerns terrain/route intersections in the GLBs. It cannot confirm the physical location of real tread edges. [Oakland sources and original geographic protocol](../berkeley/circulation-refinement/README.md)

| Region and probe protocol | Probes | Buried before → after | Distinct ways with at least one recovered probe | Fully cleared ways |
| --- | ---: | ---: | ---: | ---: |
| Berkeley, centerline | 19,263 | 112 → 82 | 29 | 21 |
| Berkeley, offsets across the walkway | 82,008 | 418 → 339 | 48 | 12 |
| Berkeley, both protocols | 101,271 | 530 → 421 | **57** | **10** |
| Oakland, centerline | 341 | 8 → 7 | 1 | 0 |
| Oakland, offsets across the walkway | 1,536 | 34 → 29 | 2 | 0 |
| Oakland, both protocols | 1,877 | 42 → 36 | **2** | **0** |

An initially buried sample is more than 2 cm below the sampled terrain. A recovered sample crosses that threshold. To count a fully cleared way, every observed point on that way must meet the threshold after the change. This explains why adding off-center samples reduces the count of fully cleared Berkeley ways from 21 to ten. The 29 centerline ways and 48 offset ways overlap; adding them would double-count targets. Identical OSM-way/XY entries are deduplicated across protocols. Counts of newly buried probes and new gaps exceeding 30 cm were zero in both cities. Existing buried and floating geometry can remain.

The centerline protocol checks each mapped segment at a maximum spacing of 5 m. The off-center protocol checks each side at up to 2 m spacing, one quarter of the mapped width from the center with a maximum offset of 1 m. Ordinary roads remain in the denominator. Berkeley had 2,578 distinct ways across the two samples and 128 with an initial burial. The lower bound is 2.21 targets per 100 sampled ways or 44.53 per 100 initially failing ways. In Oakland those denominators are 21 sampled and two initially failing ways. A single OSM way is a map feature and can represent a section of one physical staircase.

## What the cost comparison establishes

The lower bound follows from the counterfactual's locality restriction. If a sample on way A needs an edit and an edit to B cannot change A, then A must be targeted at least once. No per-way agent repair was actually executed. An oracle might fix a way in one edit; catching more cases could take repeated revisions. There is no per-way revision log from which to estimate that number, human work, inference calls, time, or money. The frozen shared rules use local survey values, geometric intersections and source feature classes. They take no OSM-ID exception list. Developing them required research iterations, including three documented rounds for the corridor correction. The zero applies only to site-specific overrides in this incremental circulation experiment.

The report separately includes the earlier corridor-only comparison on an unconstrained ground fit. Its Berkeley input/output digests are `dc5778b3…` and `dc0b1871…`. That different comparison had 52 improved ways pooled, 17 fully cleared on centerlines alone and 13 fully cleared when both sets were required. These counts cannot be attributed to the final two-stage model.

## Where to spend the next investigation

On the final Berkeley mesh, 52 samples still lay more than 50 cm below terrain, spread over 11 ways. Three ways accounted for 29 of those samples. Grouping ways whose severe failing samples lay within 10 m or 20 m of one another still produced 11 separate groups. At 40 m there were ten groups. Oakland's five remaining deep samples belonged to one way. This supports inspecting representatives of the most frequently failing ways first, with a passing control and the same survey/mesh tests. The clustering identifies where to investigate; it does not establish that bespoke edits are necessary or that one local cause explains all the errors.

## Replay

The [receipt](way-cost.json) includes full GLB digests, per-protocol and pooled counts, hashes for the generating rules and lower-bound target sets, and 10/20/40 m cluster sensitivity. Keep this full-region retrospective on the evaluator's side when creating new proposals. The development-only `worldblox.review_groups` command never reads it.

With the existing compiled Berkeley candidates, raw OSM cache and frozen Oakland transfer sources in place, run from the repository root in the project environment. The Oakland preparation command takes a fresh output directory. Skip it if the exact inputs are already present.

```sh
PYTHONPATH=. python research/review-groups/rigid_oakland.py --output build/circulation-refinement/oakland-rigid-transfer
PYTHONPATH=. python research/review-groups/way_cost.py --output build/review-group-replay/way-cost.json
cmp build/review-group-replay/way-cost.json research/review-groups/way-cost.json
```
