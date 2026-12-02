# W10 · Fixed transfer of Berkeley stereo gap filling

## Goal

Test the frozen Berkeley W09b method against a separate building with independent terrestrial scanner returns. This is one pre-declared construction execution without tuning. The second researcher grades the sealed geometry using reserved station 2 and 3.

## Requirements and acceptance checks

Use W06 photo-only sparse relief, its full flat control, and W09b photo stereo with its original construction sightline guard. Preserve original sparse faces in the final GLB. Keep all three scanners closed in the constructor. Report added, wrong and missing geometry on an independently fixed laser denominator, and separate source-camera same-capture grades.

## Constraints and assumptions

Use ETH3D's registered pinhole DSLR camera solution. ETH3D describes the published sparse triangulated keypoint matches as computed by COLMAP from images only. The supplied metric camera registration shares the survey frame with laser evaluation. This trial measures building-to-building geometry transfer conditional on calibration. F32 and subsequent studies used this scene previously. No new manual annotations and no scan-derived wall plane or geometry. [ETH3D data format](https://www.eth3d.net/documentation) · [ETH3D dataset and terms](https://www.eth3d.net/datasets)

## Approach and data flow

1. Use the first F32 fold (A) and the accepted F32 sparse-only quad with the lowest construction source index. Center a 12 m × 8 m vertical rectangle on its corner mean. Use its normal oriented toward the construction anchor, projected vertical global Z and right = up × normal. Depth bounds are −3 to +3 m. Freeze the numeric frame independently of any current output. Keep construction images and tracks from both original F32 evaluation photographs out of view selection, free-space observations and construction pair visibility. The public bundle calibration/triangulation still includes all registered imagery. The held photographs are not the independent test in this study.
2. To preserve the Berkeley image budget choose 29 evenly spaced entries (rounded linspace) from the remaining sorted image filenames, and downsample to 1,504 pixels long edge, preserving each calibrated image's aspect. Apply unchanged photo quality, ID holdout, pair ordering/limits, patch NCC, 5 cm spacing, depth caps, occlusion veto, four-view consensus and original W06 sparse triangulation. Read only source photos, calibration, and prior source proposal. Export actual metric meshes in the ETH3D frame mapped to glTF (x,z,−y). The full-flat has z=0 in the local wall frame.
3. Run the W09b fixed 25 cm guard on every quality-filtered observation of every nonwithheld registered camera with source track ID mod 5 ≠ 0. Preserve every original sparse triangle. Seal and reopen the final GLBs. Verify geometric identity, positive winding and hashes. A lack of eligible pairs or new faces is an abstention; do not switch crops or thresholds.
4. Evaluate the frozen meshes on every held same-capture eligible 10 cm track cell, the complete area and held camera rays independent of the construction subset. The independent evaluator receives numeric frame, bounds, GLBs and hashes without our grades. Keep whole-envelope coverage denominators, missing support, hard failures and source costs. Stop after the first transfer.

## Decisions and tradeoffs

The 12 × 8 m patch is a fixed neighborhood around a previously found window on one wall. Uniform sampling matches the Berkeley maximum of 29 candidate images; actual visibility can differ. Sensor-specific plumbing differs (official pinhole intrinsics and survey coordinates instead of fisheye and earth anchoring). Reconstruction thresholds and source verification stay fixed. There are no facade-specific drawn controls for this transfer.

## Verification and limitations

Use the sealed geometry and subsequent independent scoring receipts for acceptance. This study does not establish geographic or source coverage for another campus, country or camera type.
