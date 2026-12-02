# W13 independent off-axis camera

Camera 42 was fixed from the published calibration before viewing its pixels. Its direction toward the median anchor-track position differs by 26.18° from camera 230. Of 505 tracks in a central anchor rectangle, nine were visible inside the camera margin. This was the best overlap among 28 candidates that passed the frozen exclusions and 22–38° angular requirement. All known earlier W07/W12 and staircase view IDs were excluded, together with staged downloads and two adjacent frames on each side; this limits duplicate framings. The complete exclusion list, camera hashes, ranking, tie-break and site definition are recorded in the selection receipt. [Selection](fresh-selection.json)

The three openings appear in this frame. A foreground retaining wall covers both lower door corners and the lower-right corner of the left window. From the JPEG alone, nine masonry-mouth positions and six rear glazing or jamb positions are usable (1504 × 1000 source pixels). Three additional rear endpoints merge into the foreground jamb in projection and were marked ambiguous. Score only the frozen `usable` positions. Reprojection measures whether the rectangular structure appears in the right place from this camera; it cannot establish the entire door height or metric recess depth. [Independent blind marks and exact visibility](fresh-42.json) · [Original frame](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/resolve/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/giannini-hall/images_2/frame_00042.jpeg)

The validator selected and annotated separately from W13 construction. The camera was part of the provider’s original photogrammetric bundle and depicts the same building. These controls are specific to the new viewpoint. W12/W13 geometry and projected predictions were withheld from annotation. The W12 evaluator also picked camera 225's labels in a different task.

## Frozen meshes on camera 42

| Construction arm | Mouth mean / 90th percentile (px) | Mouth within 5 px | Rear mean / 90th percentile (px) | Rear within 5 px |
|---|---:|---:|---:|---:|
| W12 three-view assisted | 2.83 / 6.99 | 7/9 | 2.34 / 4.06 | 5/6 |
| W13 A, one view with 32 marks | 2.48 / 3.75 | 8/9 | 3.58 / 6.35 | 4/6 |
| W13 B, four outline marks plus detector | 22.20 / 67.74 | 3/9 | 21.17 / 39.47 | 1/6 |

All 15 nominated vertices existed in all three meshes. Arm A reproduced the visible mouths in this second camera at similar accuracy to the higher-supervision W12 model. The rear marks showed more error. Using four exterior marks and detector boxes produced much larger errors. This single camera gives no measurement of frequency across buildings or an optimum number of supervision points.

Each score verifies the candidate GLB hash and applies every node transform. The named reveal corner must match a physically emitted vertex within 30 µm in W06 local coordinates. Independent projection inverts the W06 similarity, applies camera 42’s COLMAP rotation and translation, evaluates its OPENCV_FISHEYE lens using pycolmap and scales by the actual JPEG/calibration width and height ratio. Each receipt contains the measured and projected pixel pair as well as its Euclidean error. A quadrilateral IoU is computed only for a complete visible outline. [W12 corner-by-corner](fresh-w12-grade.json) · [W13 A](fresh-A-grade.json) · [W13 B](fresh-B-grade.json)
