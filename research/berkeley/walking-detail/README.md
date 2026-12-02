# Berkeley at walking distance

The selected experiment builds from the 66-tile walking survey v4 assembly and the existing South Hall reconstruction. It produces a single campus GLB in meters. The upstream sources and geographic bounds are in the original package. The experiment uses deterministic geometry and no agent calls.

Run from the project root with the survey and OSM caches present. Supply an unused output directory and the installed Khronos validator module.

```sh
PYTHONPATH=. python research/berkeley/walking-detail/measured.py build/berkeley-walking-survey-v4 build/berkeley-walking-measured --validator /tmp/worldblox-tools/node_modules/gltf-validator --landmark build/south-hall-final
PYTHONPATH=. python research/berkeley/walking-detail/check_ground.py build/berkeley-walking-survey-v4 build/berkeley-walking-measured
```

## What the measurements establish

- **Stair corridors.** Subdivide coarse terrain where mapped stairs cross measured ground. Protect adjacent routes, building intersections and tile edges. Test the exported surface against an earlier LiDAR flight. Ground-height median absolute error across 640 comparable samples was 16.5 cm before and 12.3 cm after. At the 171 comparable samples that moved more than 2 cm it was 20.8 and 10.0 cm. The earlier flight had no usable ground at 220 of 860 sites. The measurements describe ground beneath the stairway. Individual tread dimensions need separate observations.
- **Retaining walls.** Match mapped retaining walls to differences in measured ground on either side at two offsets. The preview includes 201 segments on 25 mapped ways. The earlier flight independently supplied bank measurements at 65 segments. All 65 agreed on which side was higher, and their median absolute difference in rise was 7.4 cm. This measures the bank, not the wall face. The 10 cm backing and neutral finish are estimates.
- **South Hall.** Place the existing 58-part reconstruction at its registered location. Its entrance has building-specific photographs. Details on less visible sides include architectural inferences. A single successful facade cannot establish equivalent coverage across campus.
- **Source limits.** The matched stair view still shows partly buried treads and simplified neighboring buildings. The geometry validator reports zero errors and warnings for the assembled GLB. A valid mesh says nothing about whether an unobserved feature exists in reality.

## Trial artifacts

The numbered local build directories retain variants with inferred windows, recesses and paving. Their increased detail has no independent campus-wide accuracy grade. The selected assembly starts again from v4. The matched Blender renders, wall samples, earlier ground check, and placement receipt are in `build/berkeley-walking-measured/`. Compare the existing source-photo view in `build/south-hall-final/photo-baseline-reconstruction.jpg`.

## Testing mapped step counts

The campus stair generator already reads `step_count`. For P10 we tested whether redistributing tread elevations uniformly over a flight improved its physical profile. Run `PYTHONPATH=. python research/berkeley/walking-detail/stair_profiles.py build/berkeley-walking-survey-v4 build/berkeley-walking-measured/campus.glb`. The candidate was evaluated numerically at every mapped tread center against the actual assembly and an earlier survey. No alternate geometry was deployed. Sample counts refer to tread locations; adjacent points can share a survey cell. The candidate worsened median height agreement at changed comparable locations. Ten additional flights had an endpoint elevation difference that disagreed with the map direction or was zero. These flights need evidence that resolves the landings.
