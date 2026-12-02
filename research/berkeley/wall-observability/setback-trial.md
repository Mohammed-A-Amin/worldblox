# Measuring and fitting exported campus walls

The older flight supplied 6,810 occupied one-metre cells on 171 ordinary wall runs. The P87 shell had an exterior surface in the three-metre search strip at 6,800 cell centers. Its mean absolute distance to the independent fitted planes was 0.954 m. On 2,549 cells also sampled by the newer flight, this error was 0.887 m. The newer plane itself predicted the older one with 0.270 m mean error. This last comparison estimates the opportunity for fitting geometry. The primary plane was less accurate than the existing mesh on 17 of 102 comparable wall runs.

## Construction

Use only the construction flight to select straight mapped walls with stable inward offsets of 0.4–1.75 m, a residual p90 below 0.1 m, at least three metres of observed vertical extent and returns along at least 85% of the interior run. Select ordinary single-piece, unclipped buildings. Exclude mapped doors, passages and shelters. Try the longest supported run first on each building. Where the shell boundary reaches both ends of the run, move the vertical wall and its adjacent bottom and side vertices to the measured plane. Preserve every existing upward roof triangle. Add an 18 cm fascia and underside at the roof edge. The fascia thickness, extrapolation of the plane to its ends and extension above and below the measured band are inferred. An unmapped doorway could still exist.

Sixteen proposals yielded fourteen valid solids. Construction uses the newer flight and grading uses the older flight. The experimental compiler currently takes a pinned Berkeley edge index. Moving to a new box requires supplying that region's point-cloud crops, fitted planes and registration. The ordinary generator has no automatic wall-plane dispatcher.

## Actual mesh readback

| Scope | Independent cells with a mesh hit | Old mean absolute error | Fitted mean absolute error |
| --- | ---: | ---: | ---: |
| Three fitted walls with observations | 84 | 1.554 m | 0.159 m |
| All ordinary observed walls | 6,800 | 0.954 m | 0.937 m |

Bowles Hall improved from 1.634 to 0.165 m on 35 cells. The other two improved from 1.513 to 0.202 m on 33 cells and from 1.464 to 0.055 m on 16 cells. One neighboring Bowles Hall wall worsened by 0.0005 m. The campus-wide p90 remained 1.949 m. Eleven altered walls have no independent reference plane. Cell centers are proxies for noisy returns. Aligned returns from vegetation and equipment can still be mistaken for the wall surface.

Both matched pedestrian views show a roof overhang. The Bowles Hall view also has an irregular shadow edge beneath the roof. Both facades still lack window, door and material detail. More data is needed to establish the true roof-to-wall junction and actual street-level appearance. Retain this as a candidate.

The campus and 66 tiles reload with matching geometry, 400 buildings, 1,028 meshes, 2,012,954 triangles, 115 matching terrain edges and zero topology defects. A readback checked exact preservation of all 15,332 input upward-facing triangles on the altered structures. Rebuilding and regrading produced a byte-identical grade.

## Reproduction from the repository root

```sh
export PYTHONPATH=.
python research/berkeley/wall-observability/export_grade.py build/*junctions-cutbase* /tmp/original-wall-grade.json
python research/berkeley/wall-observability/setback_trial.py build/*junctions-cutbase* build/berkeley-measured-wall-setbacks
python research/berkeley/wall-observability/export_grade.py build/berkeley-measured-wall-setbacks /tmp/candidate-wall-grade.json
cp research/berkeley/wall-observability/setback-cameras.json build/berkeley-measured-wall-setbacks/cameras.json
blender -b -P research/berkeley/walking-detail/render.py -- build/*junctions-cutbase* build/berkeley-measured-wall-setbacks
```

[Original wall measurements](p87-export-grade.json) · [Candidate wall measurements](setback-export-grade.json) · [Fixed camera positions](setback-cameras.json)
