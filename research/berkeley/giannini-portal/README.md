# W12 · Assisted reconstruction of Giannini Hall’s three-bay entrance

Three calibrated photographs and **70 manual point observations** produced a continuous, 669-triangle stone front with a recessed central door and two recessed windows. An independently labeled fourth photograph confirmed the three opening outlines at **0.951, 0.946 and 0.913 polygon IoU**. All six clearly visible backing corners projected within 5 pixels. The model fills holes left by automatic stereo, but its smooth stone planes erase measured fine relief. [Frozen plan](PLAN.md) · [Model and controls](construction.json) · [Independent measurements](results.json)

## Construction and actual labor

The single run used frames 230, 193 and 241. An analyst placed 32, 22 and 16 points, respectively. These comprise 22 distinct landmarks with two or three calibrated rays, plus ten top-silhouette points seen in the first image. The controls cover the pier extrema, the four corners of each opening and two rear jamb corners per bay. A second analyst marked frame 225 without seeing those points or the geometry. Its new marks were first opened after the two GLBs had been sealed. [All construction marks](marks.json) · [Independent frame 225 marks and visibility](independent-225.json)

The constructor triangulated the matched bearings, estimated one masonry plane from 14 of 16 front controls and enforced rectangular openings, parallel planar backings and straight reveals. The surviving controls had 8.3 cm perpendicular RMS deviation from the front plane. The two triangulated rear jamb corners per bay fixed its depth. Their individual depths differed by 5.7 cm at the left window, 15.5 cm at the door and 4.9 cm at the right window. The opposite rear jamb of each bay uses its front edge’s lateral position because a second independent rear edge was unavailable. The central notch is a curve interpolated through three silhouette points. [Fitter](fit.py)

| Bay | Depth in original W06 frame | Depth after toe-based metric placement | Held mouth IoU |
|---|---:|---:|---:|
| Left window | 0.63 m | 0.64 m | 0.951 |
| Central door assembly | 2.04 m | 2.08 m | 0.946 |
| Right window | 0.70 m | 0.71 m | 0.913 |

The model contains genuine holes in the front stone plane, four return surfaces per hole, and opaque backing surfaces at the estimated depths. It inherits the published camera calibration, W06 local frame and W06 toe-based ground placement. No new office, interior, stair flight, whole-building shell or source texture was generated. The sign lettering, floral relief, door handles, detailed stone profiles and side/rear faces of the outer building remain unmodeled. One broad-band top silhouette simplifies the actual pilasters and cap transitions. Bright lines agreed in multiple rectified views on one left-window band, fifteen door bands and six right-window bands. These appear as coplanar strips on the backing; sparse support and occlusion make them incomplete, and the interpolation can extend a line across the wrong part of an assembly. Their material colors are representative and their physical raised depths are unknown. [Upstream capture and source rights](../giannini-views/independent-sources.md)

## What the other camera and depth measurements say

At 1,504 × 1,000 source resolution, 10/12 held masonry mouth corners projected within 5 px, with median 3.37 px and worst 13.16 px. All six independently visible rear corners projected within 5 px, with median 1.18 px and worst 4.30 px. The other six rear corners were independently marked as occluded or ambiguous and excluded. The four outer-wall corner errors ranged from 2.93 to 12.81 px. These same-acquisition projection checks distinguish recognizable shape from exact physical depth. [Held image and scoring details](results.json)

The outer portal footprint occupies 103.63 m² in the original W06 frame. Of the 3,102 full-entrance withheld track cells, 1,844 fall in this footprint. The table counts misses against that complete denominator. Each wall-normal intersection uses the nearest re-opened physical triangle when more than one surface projects to a site.

| Method | Sites covered | Within 5 cm | Within 25 cm | Mean error where covered |
|---|---:|---:|---:|---:|
| Map-flat | 1,844 | 89 | 315 | 77.5 cm |
| W06 sparse relief | 1,280 | 849 | 1,212 | 7.2 cm |
| Automatic guarded stereo | 1,489 | 910 | 1,347 | 11.5 cm |
| Assisted architectural model | 1,844 | 533 | 1,465 | 20.4 cm |

The assisted model added 118 within-25-cm sites over automatic guarded stereo, and lost 377 within-5-cm sites. Across the 170 withheld source tracks observed in frame 225, it had 159/170 first hits within 25 cm, compared with 127/170 for guarded stereo. Premature hits over 25 cm increased from 2 to 7. The original W06 region and its joint bundle-adjusted camera solution are inherited controls, so these are same-capture shape checks.

With the toe-based placement, the primary 2021 flight has 265 sites inside the portal outline; the assisted model covered all 265 and 124 were within 25 cm. The earlier flight has just 11 sites. It intersected all 11 but none were within 25 cm and the mean discrepancy was 0.91 m. The two flights cannot establish absolute accuracy of this assisted façade. [All fixed-world-site results](results.json)

## Artifacts and replay

The standalone Studio GLB is `build/giannini-portal/giannini-portal-studio.glb`. The W06-relative comparison asset is `build/giannini-portal/giannini-portal-w06.glb`. Local neutral clay views are `build/giannini-portal/portal-clay-front.png` and `portal-clay-oblique.png`, both rendered from the Studio GLB with no photograph visible. The exported ten native mesh parts contain 2–354 triangles apiece, all below 20,000. Both GLBs were reopened and compared vertex-for-vertex and triangle-for-triangle with the generated float32 surfaces.

From the project root, use the W06 photogrammetry environment, original three construction frames, its cached geometry comparisons and the independent held labels:

```sh
export PYTHONPATH=.
study=research/berkeley/giannini-portal
python "$study/fit.py"
python "$study/score_portal.py"
blender -b -P "$study/render.py"
```

A separate replay with the frozen marks reproduced both GLB hashes and all numeric construction evidence. The local fitter and grader passed Python and Ruff checks. The measured architectural prior is an assisted single-front comparison. It provides a reason to combine structural continuity with measured local relief, but a combined method would need its own future independent evaluation. [Toe placement method](../giannini-views/toe_fit.py)

## Local Studio comparison

Double-click [Open the Studio comparison](open-comparison.command) on macOS or execute that file from a terminal. The dedicated window is named **Giannini Hall - Portal and stereo**. The left model is the assisted three-bay portal. The right model is the automatic guarded reconstruction of the wider entrance. Corresponding source coordinates are offset by exactly 30 m along the horizontal façade direction, preserving their relative heights, orientations and 0.28 m/stud scale. Both model labels appear above the meshes. Studio’s native receipt confirmed 10 MeshParts and 669 triangles on the left, 3 MeshParts and 35,014 triangles on the right, and 30.000001 m of translation. A targeted capture of the actual window is under `build/giannini-portal/studio-comparison/native-window.png`. [Native verification receipt](studio-comparison.json)

The launcher opens the packed local place with its edit-mode mesh loader. If regenerating the ignored place after a fresh checkout, first restore the two sealed source GLBs, then run `PYTHONPATH=. python research/berkeley/giannini-portal/pack_comparison.py` from the repository root. Studio recreated the geometry from embedded local bytes without uploading assets. Repacking the place produced identical bytes. [Pack script](pack_comparison.py) · [Studio loader](show_comparison.luau)
