# Blind reconstruction of the Giannini Hall entrance staircase

The full front-to-front lateral span of the lowest pale exterior stone step, measured between its two outer wing bends, is **4.6344 COLMAP units**. The straight portion between its two front bends is **3.0880 units**. These photographs and calibrated relative poses were the only geometric evidence used. The operator had no architectural plan dimensions or campus-scale fit when measuring the stairs.

## Which points define each measurement?

Stand in the brick courtyard facing the building. The lowest **white** main step has a central straight nosing, two wings that visibly curve as they turn back on either side, and side returns toward the wall/rail. Four distinct points are repeatably visible. Going left to right, they are the left outer bend, the left junction with the straight front, the right junction with the straight front and the right outer bend. The two outer bends establish the lateral extent. A chamfer chord measures a straight line between endpoints across a curved wing. Measuring along its stone edge would yield a different quantity.

| Physical endpoints | Source units | Drop-one-construction-camera range | 3 px click jitter, 95% interval |
|---|---:|---:|---:|
| Lowest nosing, outer bend to outer bend | **4.6344** | 4.6305–4.6524 | 4.6230–4.6466 |
| Lowest nosing, straight front bend to bend | **3.0880** | 3.0855–3.0921 | 3.0771–3.0990 |
| Lowest left wing chord | 0.8783 | 0.8745–0.9052 | 0.8684–0.8882 |
| Lowest right wing chord | 0.8789 | 0.8727–0.8815 | 0.8569–0.9003 |
| Upper main landing, straight front of dark strip | 2.5354 | 2.5323–2.5443 | 2.5269–2.5440 |
| Upper main landing, outer bends of dark strip | 3.0994 | 3.0828–3.1008 | 3.0908–3.1076 |
| Full green doorway assembly between stone jambs at threshold, including sidelights | 0.8039 | 0.7967–0.8102 | 0.7882–0.8215 |

The upper measurements follow the visible dark safety strip inset from the rounded lip, on the highest tier of the main broad staircase. The small threshold steps farther back in the recess are separate. The doorway endpoints are the two sides of the green opening where it meets the stone at the threshold; a door-leaf width excludes the sidelights. An architectural dimension should be matched to the corresponding contour and landmark definition. [Full-resolution image coordinates](labels.json) · [Numerical results](results.json)

The *rear* tips where the lowest side returns end by the rails are a separate problem. At the left, four side cameras triangulate an exposed termination; its reserved frame 165 disagrees by 7.4 px, with a widest ray angle of only 9.7°. Its chord from the outer bend is 1.0254 units (click sensitivity 0.9536–1.0931). At the right, adjacent step ends beside the rail are visually ambiguous. Four source labels miss held-out frame 322 by 30.4 px, with a maximum fit error over 23 px. No rear-tip-to-rear-tip span was accepted. During transcription two rear crop-origin digits were corrected against the original crop coordinate labels. The numerical record retains the failed right candidate. [Rear side-view controls](heldout-rear.json) · [All point residuals](results.json)

## Verification

Each click is in the original 3008 × 2000 pixel frame. Some images were displayed as crops, or as a temporary rectification of a stair plane; their clicks were mapped back into the original camera frame. Reproduction uses the stored original pixels. The solver removes the calibrated COLMAP OPENCV_FISHEYE distortion, intersects the camera rays in the released coordinate frame, and reprojects each point with the same lens model. For each primary point, one to four *other* construction views supplement a source view. Frame 225 was held out from all position fits. On the four lowest-nosing bends its errors are 1.19, 3.94, 3.06 and 1.14 full-resolution pixels from left outer to right outer. Upper-strip points had errors up to 6.1 px; the two main jambs had 1.18 and 6.20 px. The held-out camera was part of the original provider's camera bundle. [Holdout for lower nosing and doorway](heldout.json) · [Upper contour holdout](heldout-upper.json) · [Measurement protocol](protocol.md)

Uncertainty includes 700 deterministic simulations of independent Gaussian 3 px coordinate jitter per fitted source click and a separate test dropping each contributing camera from both endpoints. Neither accounts for the geometry of the rounded edge, camera-calibration systematics or an erroneous dimension match on a drawing. The precision shown in the table is for comparison of like measurements in source units. No metre conversion was applied.

From the repository root with the pinned Giannini survey cache, run:

```sh
PYTHONPATH=. python research/berkeley/giannini-views/stair-check/measure.py
```

For a fresh cache, the parent data program's pinned release contains the COLMAP files and `images/frame_NNNNN.jpeg`; the inspected frames and current file hashes are listed in `results.json`. JPEGs acquired only for this check are under the ignored `build/giannini-stair-check/full/`. Full-resolution label numbers are independent of whether a half-resolution preview was inspected. [Pinned source revision](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/tree/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/giannini-hall) · [Camera-source fetcher](../fetch.py)
