# W09 · Filling gaps in Giannini Hall’s measured entrance surface

**Four calibrated views can reconstruct part of the blank space between sparse measurements.** After filtering new triangles against known camera sightlines, the entrance gained 22.17 m² of surface. Of the 252 newly covered held-out sites, 75 were within 5 cm and 164 were within 25 cm of their same-capture reference. The other 88 missed by more than 25 cm. Five held-out camera rays still hit geometry at least 25 cm too early. This supports an automatic source of *partial* exterior relief where calibrated photos exist. The experiment provides insufficient evidence for unattended acceptance of the entire entrance. [Frozen W09 protocol](PLAN.md) · [Frozen W09b guard](guard-protocol.md) · [Guarded grader results](guard-results.json)

## What gets generated

The algorithm projected candidate 5 cm depth layers into calibrated fisheye images, then compared small image patches for agreement. It accepted depths only when two pairs with four distinct cameras, texture and a unique depth match agreed. It connected neighboring measurements into triangles and clipped them to gaps in the previous surface. The optional sightline check dropped added triangles that stood between a camera and a known visible construction track. No source pixels are embedded. The new geometry preserves the 9,974 original sparse triangles and every one of their vertices exactly. W09 inherited the target and geographic controls from W06/W08. The new stages required **zero additional hand-labeled openings, points, camera picks or per-building agent corrections**. Neither the algorithm nor the results establish that those inherited controls can be obtained automatically at another building. [Construction method](construct.py) · [Guard implementation](guard.py) · [Original registration](../giannini-views/geographic-protocol.md) · [COLMAP multi-view stereo method](https://demuc.de/papers/schoenberger2016mvs.pdf)

## What the reopened meshes reproduce

All four methods use the same 3,102 previously withheld 10 cm track cells. Absent intersections count in that denominator. W06 and W09 use the public bundle-adjusted camera solution, so the track test measures shape relative to that capture. The physical units in this table use the original W06 metric frame.

| Export | Wall area covered / 273.53 m² | Held sites covered | Within 5 cm | Within 25 cm | Mean error on covered sites |
|---|---:|---:|---:|---:|---:|
| Full map-flat | 273.53 m² | 3,102 | 152 | 657 | 83.7 cm |
| Flat on W06 support | 113.94 m² | 2,004 | 127 | 476 | 79.3 cm |
| W06 sparse relief | 113.93 m² | 2,004 | 1,219 | 1,851 | 9.1 cm |
| W09 stereo plus sparse | 137.03 m² | 2,261 | 1,295 | 2,017 | 12.2 cm |
| W09b guarded stereo plus sparse | 136.10 m² | 2,256 | 1,294 | 2,015 | 12.0 cm |

Every original sparse site remained covered with the same prediction to 1 mm. W09b’s newly covered sites alone had **35.2 cm mean error and 96.2 cm 90th-percentile error**. Three wall-normal sites had multiple intersections separated by more than 2 mm under the existing grader’s edge tolerance. The guarded result still leaves 137.43 m² without measured coverage and 846 withheld track cells without a surface intersection. The reference distribution favors textured locations, so the accuracy counts cannot be extrapolated to the rest of the wall. [W09 scores and common-support checks](results.json) · [W09b scores](guard-results.json)

## Where the sightline check helps

W09b cast 1,064,080 rays to quality-filtered, observed **construction** track endpoints across all 458 registered cameras. Existing sparse geometry already blocked 6,936 rays by more than 25 cm. Of the other 1,057,144, 1,473 hit at least one proposed face too soon. Removing all implicated faces, including overlaps, dropped 823 of 25,863 additions. Reopening and retesting the remaining 25,040 faces introduced zero premature hits on these previously clear construction rays. [Source-ray and geometry-integrity receipt](guard-construction.json)

For evaluation we cast 1,452 held observations from 1,108 distinct raw tracks in the preselected 29-image pool, capped at 100 per view. Some tracks occur in several views. The guard recovered four of the nine **new** obstructions while keeping 33 of the 34 new accurate ray hits. Rays without an intersection are explicit.

| Held camera ray metric | W06 sparse | W09 stereo | W09b guarded |
|---|---:|---:|---:|
| First hit within 25 cm of endpoint | 796 | 830 | 829 |
| Premature first hit by >25 cm | 69 | 78 | 74 |
| Late first hit by >25 cm | 57 | 60 | 60 |
| Missing intersection | 530 | 484 | 489 |

## What the airborne measurements say

The separate 2018 flight has only **16** sites in the fixed test envelope. With the W08 five-control placement, W06 covers nine and W09/W09b cover ten. All relief variants have zero sites within 25 cm. Under the W06 original placement coverage is eight and eleven respectively, again with zero within 25 cm. These observations do not verify absolute façade accuracy. The 2021 primary flight contributed to geographic registration and is a diagnostic: after the five-control placement the sparse model has 35/648 within 25 cm at 126 intersections and both stereo variants have 40/648 at 134 intersections. The guard and the stereo fit used no airborne depth targets for selecting new faces. [Fixed-world-site measurements](guard-results.json) · [Prior geography and its development exposure](../giannini-views/geographic-protocol.md)

## Cost, assets and replay

Of 29 cached 1,504 × 1,000 images sampled every 16th frame, source overlap and triangulation geometry picked 11 for 12 stereo pairs. The sweep accepted a four-view depth at 39,954 of 109,575 grid sites before triangle and overlap checks. The initial benchmark took about 12 seconds for selection and construction and 5 seconds for the full source-ray guard on this workstation. These times exclude image transfer and original camera calibration. No LLM calls or external services were used in either construction stage. The GLBs and two acquisition-specific geographic placements are local. The experiment does not add any geometry to the campus delivery. [Camera hashes, pairs and geometry counts](construction.json) · [Placed guarded geometry receipt](guard-placement.json) · [Image provenance and reuse status](../giannini-views/independent-sources.md)

With the project’s geometry, vision and photogrammetry dependencies, the W06/W08 source files and registered every-sixteenth-frame images in place, run these commands from the project root. This study used `pycolmap==4.2.1` and `embreex==4.4.0.post1` for fast construction-ray queries. The held-ray checks below used the existing trimesh R-tree backend. Expose Embree only for the guard command if reproducing that exact backend split.

```sh
export PYTHONPATH=.
study=research/berkeley/giannini-depth
python "$study/construct.py"
python "$study/evaluate.py"
PYTHONPATH=".:/tmp/worldblox-giannini-embree" python "$study/guard.py"
python "$study/place.py"
python "$study/place.py" --guarded
python "$study/grade_guard.py"
```

The final placed artifact is `build/giannini-depth/stereo-gap-guarded-anchored.glb`. The comparative wall-normal scores apply to the unrefitted metric frame, using the same registration for every variant. The geographic placement scales all geometry uniformly by 0.96119. [W09 placement](placement.json) · [W09b placement](guard-placement.json)

**Replay check.** A second end-to-end run reproduced both unplaced GLB SHA-256 values and every numerical grade, including all camera-ray and archived-flight counts. A separate check reopened both GLBs and verified positive façade-facing winding for every original and added triangle. Python compilation, Ruff checks and formatting checks passed for this study. This research run makes no production-code changes.
