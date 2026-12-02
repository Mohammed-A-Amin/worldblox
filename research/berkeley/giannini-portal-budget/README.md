# How much supervision does Giannini Hall’s entrance need?

On this three-bay entrance, **32 marked points in one calibrated photograph reproduced the three opening mouths about as closely as 70 points across three photographs**. Both models had 10 of 12 mouth corners within five pixels in one blind photograph. In a fresh oblique view the counts were 8 of 9 and 7 of 9. The 32-point fit lost accuracy at the backs of the recesses. Four exterior points plus a detector supplied roughly plausible depths but misplaced the apertures, particularly the door. [Geometry-only comparison](../../../build/giannini-portal-budget/portal-budget-clay.png) · [Machine-readable grades](results.json)

## What each constructor received

| Arm | Manually annotated views and points | Native geometry | Source-fit time |
|---|---|---|---:|
| Three-view reference (W12) | 70 points across three views | Continuous masonry, crest and notch, three recessed openings, coplanar window/door bands. 10 parts, 669 triangles. | Different construction process |
| One marked view (A) | 32 points in camera 230. Four outer corners, 12 aperture corners, six rear-jamb corners and 10 silhouette points. | The same structural faces and silhouette, with plain back panels. 7 parts, 77 triangles. | 2.57 s |
| Outline and detector (B) | Four outer corners in camera 230 plus previously computed window and door boxes | Three recessed openings, straight top and plain backs. 7 parts, 50 triangles. | 2.27 s plus the earlier 2.71 s detector pass |

A used 38 fewer incremental facade marks (54%). B used 66 fewer (94%). All arms inherited a georegistered, 458-camera public photogrammetric solution, the selected physical entrance, and earlier geographic controls. The two new arms used 11,555 construction-only 10 cm track voxels. The savings apply to manually identifying positions on this entrance. The experiment did not measure annotation minutes, field collection costs, agent calls or the cost of obtaining calibrated coverage. [View and point protocol](protocol.md) · [Original source camera solution](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/tree/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/giannini-hall/colmap/sparse/0) · [W12 controls](../giannini-portal/README.md)

The constructor estimates a front plane from source returns falling outside the three opening regions, then casts the annotated or detected corners through the camera onto it. A second, deeper cluster of returns inside each opening establishes a possible backing plane. Each accepted opening produces four reveal faces and a back panel. The support rule requires at least eight separate voxels spread across 25% of the aperture in each image dimension; a failed backing check leaves depth unknown. All three passed in both arms. Dropping the two peer annotations also removed W12’s independent support for its decorative frame bands. No peer construction marks, W12 triangulated vertices, held marks or depth grades entered A/B construction. [Constructor](construct.py) · [W07 detector boxes](../giannini-openings/construction-proposals.json) · [A plane support](A-construction.json) · [B plane support](B-construction.json)

## Did the shapes appear in the right place?

Mean Euclidean corner error uses the 1504 × 1000 source-image grid. Parentheses show counts within five pixels among independently marked visible corners. The two blind images have different occlusions. Missing or ambiguous labels are excluded before scoring; the receipt records each eligible corner and missing prediction. All nominated corners correspond to a vertex in the reopened meshes within 30 μm. [Per-corner scores](results.json) · [Independent camera 42 projection](fresh-camera.md)

| Blind image and feature | W12, 70 marks | A, 32 marks | B, 4 marks |
|---|---:|---:|---:|
| 225, masonry mouth | 3.94 px (10/12) | 3.93 px (10/12) | 31.44 px (2/12) |
| 225, rear corner | 1.64 px (6/6) | 3.38 px (5/6) | 27.31 px (0/6) |
| 42, masonry mouth | 2.83 px (7/9) | 2.48 px (8/9) | 22.20 px (3/9) |
| 42, rear corner | 2.34 px (5/6) | 3.58 px (4/6) | 21.17 px (1/6) |

The second evaluator selected camera 42 from camera poses and track overlap before seeing its pixels. It looks toward the facade from 26.18° away from the anchor direction. A foreground wall hides both door feet. Camera 225 already served the W12 experiment. Both images share the provider’s calibration with construction. A third preregistered image, 218, exposes only the right edge of one window. On its two mouth corners W12/A/B averaged 2.72/3.17/3.34 px. On two rear corners the errors were 1.16/1.79/8.46 px, measured separately at 1050 × 698. [Blind 225 observations](../giannini-portal/independent-225.json) · [Blind 42 observations](fresh-42.json) · [Partial 218 observations](held-218.json)

## Physical shape and placement

Of 3,102 held camera-bundle sites in the study envelope, 1,844 fell inside the W12 external silhouette. All arms used this same mask, including opening interiors. The depth grader takes the outermost mesh surface at the sample position. A second score restricts all three arms to the same 1,713 sites with three predictions. An oblique first-hit ray check tests whether a nominally convincing recess is blocked by a premature surface. [Grader and masks](score.py)

| Shared measurement | W12 | A | B |
|---|---:|---:|---:|
| Covered / 1,844 sites | 1,844 | 1,787 | 1,720 |
| Within 5 cm / 1,844 sites | 533 | 715 | 592 |
| Mean absolute depth error, 1,713 common sites | 0.200 m | 0.218 m | 0.356 m |
| Within 5 cm / 1,713 common sites | 515 | 681 | 591 |
| Within 25 cm / 170 eligible camera 225 rays | 159 | 155 | 128 |
| Rays early / late by >25 cm / missed | 7 / 4 / 0 | 10 / 4 / 1 | 19 / 13 / 10 |
| Inferred recess, left window / door / right window | 0.63 / 2.04 / 0.70 m | 0.67 / 2.02 / 0.73 m | 0.66 / 1.96 / 0.64 m |

These measurements use split tracks from the same photogrammetric model. Independent ground truth for the three recess depths is unavailable. The older airborne laser survey supplied only 11 eligible fixed-footprint returns for the geographically placed mesh. Coverage was 11, 10 and 10; no arm came within 25 cm at any of them. Mean errors on their respective covered returns were 0.91, 1.05 and 1.05 m. The portal experiment supports reducing annotation for an already calibrated entrance; campus coverage, absolute 1:1 placement, occluded details and transfer to another building remain unestablished. [Geographic and relative measurements](results.json)

## Replay

From the repository root with the W06/W07 inputs, W12 sealed assets, held-data caches, project Python environment, pycolmap 4.2.1 and Embree bindings available, run the following. The replay writes new candidate GLBs into a temporary subdirectory, grades them against the original masks, and verifies the original data before and after. It checks four GLBs byte-for-byte, all constructor fields except runtime, the point counts, all six independent camera-42 denominators and within-five counts, and their mean pixel errors to 1e-8 px. The verified grade SHA-256 is `8e03b5cc20ed458bc142dde0557cee5226e3408fa5bbb0427f7680ed0a97058e`. [Replay receipt and input hashes](replay.json) · [Camera and track cache](../giannini-views/fetch.py)

```sh
export PYTHONPATH=/tmp/worldblox-colmap-4.2.1:/tmp/worldblox-giannini-embree:.
/tmp/worldblox-env/bin/python research/berkeley/giannini-portal-budget/replay.py
/tmp/worldblox-env/bin/python research/berkeley/giannini-portal-budget/render_budget.py
```

The A and B packages each contain a W06-relative GLB and a geographically placed Studio GLB. The clay render uses the W06-relative GLBs from all three arms with one camera, scale and light; it uses no source-photo texture. [A Studio GLB](../../../build/giannini-portal-budget/A/giannini-portal-studio.glb) · [B Studio GLB](../../../build/giannini-portal-budget/B/giannini-portal-studio.glb)
