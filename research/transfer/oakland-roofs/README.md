# Oakland native roof transfer

**The fixed Berkeley gate improved eight measured Oakland roofs by more than five centimetres, with zero measured regressions above that threshold.** It chose native LoD2.2 for 13 of 36 building or part footprints and preserved all 1,114 eligible reference ray hits. The eight-example Berkeley model selected more roofs and further reduced average error, but introduced one large error. Both selectors used zero Oakland training labels, per-building overrides or paid model calls. One Oakland neighborhood establishes regional transfer under a different survey pair. [Frozen protocol](protocol.md) · [All 36 cases, hashes and subgroup scores](results.json)

| Policy applied in Oakland | Native substitutions / 36 | Mean roof p90 error, m | Improved / worsened by >5 cm | Roofs above 2 m | Held-out ray hits / 1,114 | Building triangles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing Worldblox shells | 0 | 1.208 | 0 / 0 | 3 | 1,114 | 14,724 |
| Use every valid native solid with fallback | 35 | 0.651 | 19 / 1 | 2 | 1,092 | 4,578 |
| Frozen 5 cm construction gate | 13 | 0.932 | 8 / 0 | 3 | 1,114 | 10,650 |
| Frozen eight-example Berkeley model | 23 | 0.822 | 13 / 1 | 4 | 1,114 | 7,488 |

The error columns weight each of the 21 scored roofs equally using paired ray locations and each roof's 90th-percentile absolute vertical discrepancy. The 15 remaining footprints had fewer than 20 screened common samples. Independent-hit coverage is shown for all 36. The alternatives share 1,092 common hit locations. Seventeen of 22 complete footprints and four of 14 boundary-clipped footprints were scored. The conservative gate retained all four scored clipped roofs. On the 17 scored complete footprints, the four mean errors in table order were 1.055, 0.571, 0.714 and 0.690 m. Simultaneous improvement in mean error and a worsening tail can happen. On w431587553, the learned model picked native despite construction p90 increasing from 2.026 to 2.952 m; older-flight p90 increased from 1.992 to 2.696 m. The 5 cm gate retained the original. [Per-roof substitutions and errors](results.json)

The input was the existing ordinary Oakland Worldblox build in the four-tile Cleveland Cascade grid, with the handwritten default shell generator. Each competing native model used real, non-withheld raw returns inside a 5 m buffer of the submitted footprint. The unchanged Berkeley preprocessing uses class, return order, elevation, footprint and imagery to infer roof labels. The native solver fits bounded planes and intersects them to produce a solid. This trial tested two decisions about when to use that solid. Only the ridge model was learned from Berkeley labels, using eight western examples at a different input density. The 5 cm hand rule uses construction measurements only. The unconditional alternative tests the external solver directly. [Native reconstruction algorithm](https://innovation.3dbag.nl/roofer/reconstruct_params.html) · [Construction rule and grader](../../berkeley/roofer/campus_grade.py) · [Learned selector](../../berkeley/roofer/learn.py)

Oakland's primary 3DEP dataset `CA_AlamedaCo_2_2021` is the **2019 QL1 acquisition**, according to the work-unit metadata. The independent San Francisco coastal survey collected its data in 2010. The audit verified hashes of 65 primary and 15 earlier raw point files and counted 1,225,736 and 79,336 non-withheld points respectively inside the grid. They shared zero point-file hashes and their in-grid raw GPS timestamp ranges are disjoint. NAIP 2022 screens vegetation in both runs. The earlier acquisition cannot adjudicate construction or roof changes since 2010. [Alameda work-unit metadata](https://www.fisheries.noaa.gov/inport/item/79240) · [Earlier survey metadata](https://www.fisheries.noaa.gov/inport/item/50115) · [Geometry and capture audit](audit.json)

Native construction took 17.1 s on the cached run, including 5.04 s inside the per-building solver/conversion block. Thirty-five native GLBs contained 3,866 triangles in total. All 35 reloaded as closed, correctly oriented positive volumes with positive face areas and zero Khronos validator errors or warnings. One native solid failed the closed-mesh check and fell back to Worldblox. The policy totals also include retained Worldblox geometry. Individual exported GLBs were graded; this trial did not assemble a textured Oakland map or evaluate wall appearance. [Timings and failure details](results.json) · [Per-model audit](audit.json)

## Replay

From the repository root use the project Python environment. The initial Oakland original assembly, its pinned source cache and native Roofer binary are required. The native executable digest is pinned to the macOS binary used for Berkeley; other platform builds need their own provenance record. Use a fresh working directory for construction. The construction-only phase supplies missing values for the older height arrays and seals the selectors before the second invocation reads either reference raster. The input adapter exposes only hash-verified Oakland point files under a temporary reader slot, preserving the original Berkeley native preparation code. [Oakland source and baseline replay](../../review-groups/rigid_oakland.py) · [Experiment](replay.py) · [Audit implementation](audit.py)

```sh
out=build/oakland-roofs-replay
export PYTHONPATH=.
python research/transfer/oakland-roofs/replay.py construct --output "$out" --binary /tmp/worldblox-roofer-1.0.0/bin/roofer
python research/transfer/oakland-roofs/replay.py grade --output "$out" --report "$out/results.json"
python research/transfer/oakland-roofs/audit.py --folder "$out" --report "$out/audit.json" --validator /tmp/worldblox-tools/node_modules/gltf-validator
```

Expect identical geometry, selection and score fields on the same snapshots. Wall-clock measurements are part of the frozen receipt, so a new construction run has a different receipt hash.
