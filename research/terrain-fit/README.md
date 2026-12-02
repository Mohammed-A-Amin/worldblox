# Fit the terrain once per tile

A shared robust fit reduced 90th-percentile vertical error on 66 Berkeley tiles and transferred to nine tiles in Rotterdam using the same parameters. It moves the existing terrain vertices to fit nearby measured ground. Border posts, triangle connectivity, texture registration and the number of triangles stay fixed. The Berkeley adapter exposes direct 1 m class-2 observations. The Dutch study adapter reads direct 0.5 m AHN ground cells. Each tile runs offline, with zero location-specific agent edits.

The starting point is Bernal and Witzgall’s fixed-triangulation elevation fitting. Each observation gives a linear equation in the three heights of the triangle covering its horizontal position. We anchor each interior post to its initial height with unit weight, fix every shared border, and solve four rounds of reweighted least squares with a 10 cm Huber transition. A direct least-squares control uses one solve. Both methods exclude missing observations. The regional mesh continues to cover unmapped ground using its existing interpolator. [NIST terrain fitting](https://www.nist.gov/publications/triangulation-based-l1-fitting-terrain-surfaces) · [Huber loss](https://doi.org/10.1214/aoms/1177703732) · [Frozen protocol](protocol.md)

| Independent comparison | Ground positions | Original p90 | Least-squares p90 | Robust p90 | Original → robust above 20 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Western Berkeley, selection | 503,631 | 11.75 cm | 11.46 cm | 10.93 cm | 14,268 → 10,656 |
| Eastern Berkeley, geographic check | 439,560 | 12.99 cm | 13.36 cm | 11.52 cm | 20,531 → 14,292 |
| All Berkeley, including buffer | 1,016,943 | 12.22 cm | 12.16 cm | 11.11 cm | 36,670 → 26,219 |
| Rotterdam, geographic and sensor transfer | 284,157 | 16.39 cm | 14.65 cm | 13.32 cm | 20,532 → 14,504 |

The robust rule won in western Berkeley. The regional p90 improvement is 1.11 cm over Berkeley and 3.06 cm in Rotterdam. Sixty Berkeley tiles improved, and six worsened by at most 0.43 cm. All nine Dutch tiles improved. The fixed mesh contains 271,260 closed terrain triangles in Berkeley and 39,168 in Rotterdam. Uniform 2.24 m terrain previously achieved 9.37 cm p90 in Berkeley at 1,049,272 triangles. [Berkeley results](berkeley.json) · [Rotterdam results](rotterdam.json) · [Uniform fine-grid comparison](../berkeley/ground-roof-evaluation/terrain-resolution.json)

The Berkeley benchmark uses actual return coordinates from the earlier survey and the established exposed, low-slope, paired ground screen. The Dutch comparison uses all 284,157 cells with data in both acquisitions out of 739,600 eligible raster centers. Buildings, water and other no-data areas create gaps. Both acquired surfaces can include changes between captures. This is a test on two urban areas in two countries. It leaves other landscapes and sub-meter street features open. [Alameda construction survey](https://www.fisheries.noaa.gov/inport/item/71712) · [Earlier independent survey](https://www.fisheries.noaa.gov/inport/item/58957) · [AHN survey products and datum](https://www.ahn.nl/dataroom)

## Complete campus candidate

The compiler exposes the rule via `--fit-ground` for survey adapters supplying direct ground observations. The terrain mesh, paved and grass overlays, and door thresholds use the same fitted faces. A complete build preserved the 1,538,346-triangle base scene, checked 115 tile borders, and passed all 68 glTF validations with zero warnings or errors. A separate assembly retained all 58 detailed South Hall nodes and independently passed the Khronos validator. Its 400 building packets and 66 environment packets were regenerated.

The 50,105-point independent campus ground check on the serialized asset improved from 29.79 cm to 25.76 cm p90. All 18,281 ordinary road samples and all 17,961 groundcover probes retained support. On 2,577 ways, 34 stair burial findings cleared and 12 new findings appeared, ten on stairs and two on bridges. The number of ways with at least one finding fell from 87 to 74. The feature-level grader still sees 84 affected stair positions and six bridge positions. Keep this candidate opt-in while auditing the remaining walking-surface tradeoffs. These counts represent observed mesh conflicts, and do not directly measure paid or human interventions. [Asset-bound checks](build-check.json) · [Stair and bridge follow-up](../berkeley/circulation-refinement/README.md)

## Replay

From the repository root with the project's Python environment, run the following. Retain the original pinned Berkeley cache. The two Dutch URLs in the receipt serve different acquisitions of sheet 37HN1. The compiler and benchmark require no account.

```sh
export PYTHONPATH=.
mkdir -p build/terrain-fit/ahn
curl -fsSL https://basisdata.nl/hwh-ahn/ahn4/02a_DTM_0.5m/M_37HN1.zip -o build/terrain-fit/ahn/ahn4.zip
curl -fsSL https://basisdata.nl/hwh-ahn/AHN5/02a_DTM_50cm/2023_M_37HN1.TIF -o build/terrain-fit/ahn/ahn5.tif
python research/terrain-fit/evaluate.py berkeley --output build/terrain-fit/berkeley.json
python research/terrain-fit/evaluate.py rotterdam --output build/terrain-fit/rotterdam.json
cmp build/terrain-fit/berkeley.json research/terrain-fit/berkeley.json
cmp build/terrain-fit/rotterdam.json research/terrain-fit/rotterdam.json
python -m worldblox.build --survey-canopy --fit-ground --policy worldblox/data/policies/roof-v1.json --output build/fitted-replay
python -m worldblox.verify build/fitted-replay
python -m pytest -q tests/test_terrain_fit.py
```
