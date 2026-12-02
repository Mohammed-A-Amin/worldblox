# How much does an evaluator need to measure?

One successive-halving bracket needed 253 physical candidate/building evaluations against 629 for exhaustive selection, a 59.8% reduction. Each evaluation built and serialized a mesh and traced rays against it. The staged and exhaustive evaluators ran with separate caches and took 2.56 s and 5.78 s respectively on the recorded local run, excluding shared data loading. With the random programs removed, the comparison was 135 versus 323. The exhaustive development scores matched the original archived scores exactly. [Protocol](protocol.md) · [Full per-candidate evidence](results.json) · [Timing](timing.json) · [Hyperband](https://jmlr.org/papers/v18/16-558.html)

The diverse initial four roofs led to r3-a1. Exhaustive evaluation chose r3-a6. On all 17 development roofs their combined scores were 0.50358 and 0.50501. On 11 eastern roofs the staged winner scored 0.52226 versus 0.51717 for the exhaustive winner, but its pooled p90 absolute error rose from 1.806 m to 1.850 m. Eight fixed alternative starting orders produced four different winners. Keep staged evaluation as an optional development accelerator. Use the full suite for finalists and track upper-tail error and coverage explicitly. This trial replays existing proposals. It does not measure savings in actual agent conversations or guarantee a gain on a fresh city.

From the repository root with the pinned Berkeley sources, reproduce the numerical record separately from machine-dependent timings.

```sh
PYTHONPATH=. python research/berkeley/evaluator-budget/compare.py --output build/evaluator-budget-replay.json --timing build/evaluator-budget-replay-timing.json
cmp research/berkeley/evaluator-budget/results.json build/evaluator-budget-replay.json
```
