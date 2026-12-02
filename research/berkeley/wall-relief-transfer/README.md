# W03 · Airborne coverage of campus walls at window height

The airborne returns resolve some upright wall planes, but there was too little connected surface coverage to reconstruct window-level relief across the Berkeley campus. Across 466 source-selected wall patches, the terrestrial reconstruction method produced a single 12 cm triangle. No return from the independent flight fell on it. A 50 cm grid recovered scattered coarse surface geometry. This experiment supports retaining the shared building shell wherever facade detail lacks direct observations.

## Construction

W01 identified 1,029 isolated ordinary wall runs on 261 Berkeley building parents. The 2021 flight supported an upright plane on 466 runs from 191 parents. The other 563 runs abstained before patch selection. On each measured run, the construction selected the best observed 6 × 3 m rectangle inside the window-height band using only the newer flight. These patches sum to 8,388 m² and contain 104,441 eligible raw returns, averaging 12.45 returns/m² across the selected surfaces. The nominal area is the sum of patch rectangles. It does not measure total campus facade area. [Source-only protocol](protocol.md) · [Frozen patch coordinates](registration.json) · [W01 filtering and upright-plane estimation](../wall-observability/planes.py)

The fixed method needs three nearby returns to estimate a cell's depth and three neighboring supported centers to emit a triangle. The hierarchy fills a fine cell only where a coarser measured triangle spans it. It has no independent source of detail. The source crops omit laser trajectories, so only the measured component of F39b is applicable. [F37 depth grid and triangulation](../../transfer/facade-view-coverage/relief.py) · [F39b hierarchy](../../transfer/facade-view-coverage/fill.py)

| Construction grid | Supported cell centers | Patches with triangles / 466 | Actual triangles | Projected surface area |
|---|---:|---:|---:|---:|
| 4 cm | 149 | 0 | 0 | 0 m² |
| 8 cm | 658 | 0 | 0 | 0 m² |
| 12 cm | 1,325 | 1 | 1 | 0.0072 m² |
| 4/8/12 cm measured hierarchy | 159 including interpolated centers | 1 | 9 | 0.0072 m² |
| 50 cm coarse diagnostic | 6,775 | 193 | 3,662 | 457.75 m² (5.46%) |

The sole 12 cm triangle was on run `w185769348-e0002`. The hierarchy subdivided that same footprint into nine faces. The projected areas come from independently reopened GLBs. Finite grid centers can be isolated or separated by excessive depth discontinuities. [Method-level results](results.json) · [Compressed complete 466-patch audit](per-patch.json.gz)

## Independent flight

The 2018 acquisition supplied 1,693 eligible individual returns inside the identical 2021 rectangles. Zero 4 cm cells and zero 50 cm cells passed the three-return and depth-spread rule in this flight. The individual returns therefore provide a weaker diagnostic. On fine surfaces there were zero hits. On the coarse mesh, 89 returns on 38 patches hit physical triangles. At those same 89 sites, mean absolute depth error was **9.83 cm** for coarse geometry and **11.27 cm** for the measured source plane. Twenty-four versus 22 hits were within 5 cm. Fifteen sites improved by at least 5 cm and 11 worsened by at least 5 cm. There were no ground-truth window, sill or frame labels. Temporal changes and misalignment between flights can contribute to the measured errors. The conclusion applies to these airborne sources, filters and registered rectangles. [2021 Alameda County lidar](https://www.fisheries.noaa.gov/inport/item/71712) · [USGS Northern California independent collection](https://www.fisheries.noaa.gov/inport/item/58957)

The 75 W01 ordinary wall runs independently confirmed at plane scale were a post-construction evaluation group (51 parents, 1,350 m²). Every fine method emitted zero triangles in this group. At 50 cm, 52 patches emitted 1,183 triangles covering 147.87 m². On 66 of the 803 individual held-out returns, coarse geometry averaged 10.10 cm error and the plane averaged 9.54 cm. Four improved by at least 5 cm and ten worsened. Plane repeatability across flights offers no evidence here for individual facade details. [W01 cross-flight evidence](../wall-observability/coverage.json) · [W03 stratum results](results.json)

## Replay

From the repository root with the project research dependencies and W01 crops present, run the phases in order. `register` reads the mapped edges, 2021 measurements and 2021 primary planes. `build` exports the physical geometry. Only `grade` opens the 2018 observations and previous W01 two-flight labels. The W01 flight identifiers are `CA_AlamedaCo_3_2021` and `USGS_LPC_CA_NoCAL_Wildfires_B5b_2018`. Each crop and ground raster is checked against its source hash. The v4 campus is separate from these diagnostic meshes.

```sh
export PYTHONPATH=.
python research/berkeley/wall-relief-transfer/trial.py register
python research/berkeley/wall-relief-transfer/trial.py build
python research/berkeley/wall-relief-transfer/trial.py grade
python -m pytest -q research/berkeley/wall-relief-transfer/test_trial.py
```

The frozen source registration has SHA-256 `b65ff4280897158081ee2204aec4f9eeb2205e4dcfd96961bc08bb4b8af12069`. The construction manifest has SHA-256 `63b9923b17cb9da500f770a06feec995f458fbde50f4d93bcc3b05f3507a9ccd`. Diagnostic GLBs and the uncompressed full per-patch record are emitted under `build/wall-relief-transfer/`; methods with zero triangles have a null asset in the manifest.
