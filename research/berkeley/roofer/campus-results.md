# What we would generate for Berkeley

For this campus, fit the original roof mesh to measured heights and use native planar geometry as a guide where eight nearby measurements agree. Keep the original floors, shape in plan, detailed facade models and texture coordinates. The ordinary Worldblox compiler now supports this as an option. Once the source package is prepared, the compiler runs without model inference. Use whole native solids selectively when triangle cost is important. We found a measurable tradeoff between reducing mesh size and protecting the worst roofs. [Trial ledger](../../TRIALS.md) · [Protocols](campus-protocol.md) · [Actual exported campus measurements](campus-results.json)

## Density, coverage and computation

All campus methods used the same 400 mapped features, construction flight and published native solver. South Hall's specialist model was kept out of the automatic roof comparison. We selected one measured return per 30 cm cell so adjacent samples cover roof planes, retaining 3,407,615 of 31,454,574 eligible returns. The native authors report good results near ten points per square metre. The 1 m method converted measured cell heights into a sparse proxy cloud. The full-resolution package processed individual raw crops, including raw ground. The implementations therefore differ in batching and ground representation as well as roof-point density. Timings include local input preparation, native computation and shell export using cached downloads. [Native implementation](https://github.com/3DBAG/roofer/tree/v1.0.0) · [Roofer input guidance](https://innovation.3dbag.nl/roofer/data_requirements.html) · [Construction LiDAR](https://www.fisheries.noaa.gov/inport/item/71712) · [Independent comparison flight](https://www.fisheries.noaa.gov/inport/item/58957) · [NAIP imagery](https://publish.data.ca.gov/dataset/naip-2022-4-band-60cm-california)

| Geometry package | Valid solids / 400 | End-to-end time | Reference hits / 43,478 | Mean per-building p90 on common support |
| --- | ---: | ---: | ---: | ---: |
| Existing Worldblox shells | Existing meshes | Reference | 43,478 | 1.559 m |
| 1 m reduced cloud | 337 | 6.4 s | 43,478 | 7.325 m |
| Actual returns, one per 30 cm cell | 337 | 220.1 s | 43,478 | 1.232 m |
| Full-resolution raw crops | 327 | 581.6 s | 43,122 | 1.295 m |

The last column compares exactly 43,122 positions common to all methods, aggregating per building for the 273 buildings with at least 20 common sites. An unavailable native solid uses the existing mesh. All exported native GLBs passed the Khronos validator. The 30 cm method is the best tested package for generating candidate roof planes here. As an unconditional replacement on its own larger comparable support, it improved 184 buildings and worsened 34 by more than 5 cm. Earlier-flight agreement measures roof elevation and can include real changes between captures. [Matched measurements](matched.json) · [1 m method](campus-reduced.json) · [30 cm method](campus-decimated.json) · [Full raw campus](campus-full-density.json) · [28 named raw controls](campus-raw.json)

## What to import

| Assembly | Mean per-building p90 on 275 roofs | Roofs over 2 m | New crossings above 2 m | Improved / worsened by over 5 cm |
| --- | ---: | ---: | ---: | ---: |
| Guarded campus control | 1.594 m | 41 | – | – |
| 54 native substitutions with existing atlas | 1.544 m | 42 | 2 | 33 / 2 |
| 46 substitutions that also protect foundations | 1.552 m | 42 | 2 | 27 / 2 |
| Foundation-checked native plus fitted remaining shells | 1.475 m | 39 | 2 | 183 / 31 |
| Fitted campus plus conservative native-disagreement gate | 1.499 m | 38 | 0 | 182 / 30 |
| Normal compiler with the native-guided, fixed-topology fit | 1.499 m | 38 | 0 | 182 / 30 |

These results come from the reopened full assemblies, with the same 43,477 screened hits in each. The study-specific lattice used in the first table and the production grader differ by one hit. For the compact combined model, 46 native replacements save 23,740 triangles, 309 other compatible shell nodes receive locally fitted positions and normals, and all 58 South Hall meshes match the original landmark. The conservative rule keeps only one of the 46 compact substitutions. It reduces the eastern severe count from 15 to 13, equal to the eastern control. For a generation default that prioritizes current measured quality across individual roofs, the simpler fixed-topology option gives almost the same conservative result and writes matching regional and tile meshes. [Scene comparison](campus-results.json) · [Physical shell substitutions](supported-review.json) · [Fusion evaluation](fusion.json) · [Fusion round trip](fusion-verification.json)

At walking height, the first 54 native substitutions introduced 89 perimeter stations with a new gap over 30 cm. The foundation rule restored the affected eight shells. Across all 399 automatic building features of the combined campus, 48,437 common perimeter rays found 121 original gaps, 68 remaining and zero new ones. Three narrow features had no stations after the inset. This measures contact with rendered terrain; the real foundation of an elevated structure still needs independent evidence. [Initial check](foundations.json) · [Foundation-safe set](foundations-supported.json) · [Whole-campus audit](foundations-combined.json)

## What the agents should do

Each region supplies a few representative, difficult and passing cases for a shared change. Rebuild the exported geometry and measure coverage, tail error, footprint and ground contact. Habitat, architecture and evidence can differ within a single region. Exclude the case from automatic acceptance when competing geometries cannot be distinguished by the available observations; keep a random audit alongside the review queue. [Shared case packets](../../review-groups/README.md) · [Audit design](../refinement-routing/README.md)

Successive halving used 253 physical evaluations instead of 629 across 37 frozen generator programs. It chose another rule with a slightly higher eastern combined score and a 4.4 cm worse pooled p90. Eight training-building labels gave almost the same eastern mean roof error as all 95 eligible western labels (1.361 vs 1.360 m) for this particular learned selector. Some western example orderings performed substantially worse. This is a study of sample efficiency, and an independent comparison in Oakland also found a serious individual regression with the learned version. Preserve individual failures in the acceptance decision. [Evaluator timing and controls](../evaluator-budget/README.md) · [Selection examples, coefficients and controls](learning.json) · [Oakland transfer](../../transfer/oakland-roofs/README.md)

We also computed what an evaluator could achieve if it already knew the correct answer for each building and could choose the best of the eight tested alternatives. On 273 measured buildings its mean p90 was 1.018 m. **Twenty buildings still exceeded 2 m with every available alternative.** A fresh observation, another generator family or a verified change in the date of the real building is needed to explain those cases. This bound is only for the tested geometry library and shared earlier-flight sample locations. [Per-building oracle](library-oracle.json)

## Source age and facades

A simple check of mapped start dates against the 2021 acquisition flagged four features, covering the Undergraduate Academic Building and Bancroft Parking Structure. Berkeley confirms both projects postdate the scan. The Gateway also postdates the scan, but its footprint has no start date and gets missed. Of 400 features, 370 lacked a parseable start date. A grader must distinguish missing dates from verified currency. The Gateway's project drawings describe a roof coping around 27.7 m above the Morgan Bikeway passage and a lower terrace around 21.0 m above that same reference. Those are design dimensions. Neither older flight can validate the 2026 exterior. [All map date checks](source-epoch.json) · [OSM start date](https://wiki.openstreetmap.org/wiki/Key:start_date) · [Undergraduate Academic Building](https://capitalstrategies.berkeley.edu/undergraduate-academic-building) · [Bancroft](https://capitalstrategies.berkeley.edu/bancroft-parking) · [Gateway timeline](https://capitalstrategies.berkeley.edu/gateway) · [Gateway project description](https://capitalstrategies.berkeley.edu/sites/default/files/2021lrdpeir_addendum1-gatewaynewacademicbuilding-final_withappendices.pdf)

399 campus features still lack an independently registered facade in the delivered review. Validate specific opening geometry with metric plans, licensed design records or overlapping calibrated photographs with a held-out view. Cross-photo consistency alone cannot establish a facade's absolute translation, window depth or construction date. [South Hall physical model and limits](../south-hall/README.md) · [Berkeley window trials](../automatic-openings/README.md) · [Calibrated ETH3D trials](../../transfer/eth3d-openings/README.md) · [Design geometry and scan checks](../../transfer/ifc-exterior/README.md)

## Reproduce

Use a fresh output directory for each build and the data preparation steps in the repository README. In the normal compiler, `--fit-roofs` activates the primary-only fit. Supplying `--roof-guides` activates the locally corroborated plane fit after checking the OSM snapshot, survey, imagery, frame and individual GLB hashes. Missing reference or surface data stays explicitly ungraded or coarse. A fresh Nairobi comparison generated the same GLB with the new option enabled and disabled, and all 13 features recorded insufficient observations. Berkeley's normal guided run exported 66 separate tiles, an assembled scene and a scale fixture. All 68 GLBs passed the Khronos validator without errors or warnings. [Native preparation and output contracts](README.md) · [Compiled scene metrics](campus-results.json)

```sh
python -m research.berkeley.roofer.campus decimated --binary /path/to/roofer --region build/berkeley-fitted-terrain --output build/my-native-guides
python -m worldblox.build --policy worldblox/data/policies/roof-v1.json --survey-canopy --fit-ground-preserve-routes --roof-guides build/my-native-guides --output build/my-guided-campus
python -m worldblox.verify build/my-guided-campus
```

The native input-preparation experiment uses the Berkeley projected CRS and pinned local source collection. The normal compiler accepts the validated guide format and metric scene frame. Another high-detail region needs a compatible point-cloud adapter or a trusted survey-model importer. The global low-evidence pathway already produces a geographically placed scene. [Regional adapters](../../region-to-roblox.md)
