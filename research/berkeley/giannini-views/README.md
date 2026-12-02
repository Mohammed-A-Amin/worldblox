# Giannini Hall · reconstructing a real Berkeley entrance from existing photographs

The Nerfstudio Giannini Hall release contains 458 calibrated camera views, 212,187 triangulated points and 1,484,225 observations of those points. A single camera model accounts for the fisheye distortion. The frontal photograph shows the signed southeast entrance, its tall windows, exterior stairs and brick landing. A sample original photograph contains no GPS. The published reconstruction is in arbitrary coordinates. The pinned source files and independently identified university records are listed below. This study concerns a single entrance. [Original Nerfstudio collection](https://github.com/nerfstudio-project/nerfstudio/blob/main/nerfstudio/scripts/downloads/download_data.py) · [Pinned source files](https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/tree/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/giannini-hall) · [University building plans, renovations and source reuse](independent-sources.md)

## Shape inside the photograph collection

W06 used the first four of every five sparse point IDs for construction, filtered by track length and reprojection error. Thirty-five percent of the withheld 10 cm sites had no triangle in the original sparse mesh. On the surfaces the photographs did support, measured depth worked better than simply drawing a flat rectangle. All shape scores below use the same 3,102 withheld sites and camera bundle; they measure interpolation within one capture. The depth unit initially came from a mapped facade width. [Source split, parameters and controls](protocol.md) · [Original mesh and flat grades](results.json)

| Construction method | Projected area of 273.53 m² | Held sites covered | Within 5 cm | Within 25 cm |
| --- | ---: | ---: | ---: | ---: |
| Full flat mapped face | 273.53 m² | 3,102 | 152 | 657 |
| Flat at median depth, same sparse support | 113.94 m² | 2,004 | 127 | 476 |
| Sparse measured geometry | 113.93 m² | 2,004 | 1,219 | 1,851 |
| Sparse plus four-view stereo with sightline check | 136.10 m² | 2,256 | 1,294 | 2,015 |

The four-view rule selected camera pairs using shared features, triangulation angle and a fixed camera budget. It added geometry where two disjoint pairs agreed. The final check discarded added faces that prematurely interrupted previously clear construction rays. All original sparse faces survived. Of the 252 extra held sites covered, 164 were within 25 cm. Five held-camera sightlines gained an early opaque intersection; the same-capture free-space check has 1,452 rays. The final surface visibly contains gaps, especially across low-texture masonry. [W09 and W09b method, costs and physical checks](../giannini-depth/README.md)

A separate semantic generator recovered the two principal windows and central door from nine selected images; four more camera angles improved on five arbitrarily spaced images. Across five grading photos, 7/13 fully visible opening observations matched the recovered features, with six upper-window misses. The doorway is less certain than the two front windows. Its planar proposal is distinct from the observed physical relief and was excluded from the surface inspection asset. [Camera selection, meshes and grades](../giannini-openings/outcome.md)

## Absolute placement and scale

We tested three ways to locate the reconstruction in the campus frame. The first used a mapped exterior width and primary ground height. The second fitted a 3D similarity to five identifiable paving and stair features on the 2020 city orthophoto. The third triangulated four physical stair corners directly in several undistorted camera rays and used their matching 2020 aerial positions and primary ground to determine scale, orientation and translation. All three make assumptions about which features correspond. The last two use a few human marks for the region. [Controls and preregistrations](geographic-protocol.md) · [2020 paving and stair marks](geographic-marks.json) · [Four photo-to-aerial control positions](toe-fit.json) · [Independent camera measurements](stair-check/README.md)

A different reviewer picked the four stair corners and three paving-stripe crossings in an untouched municipal 2014 orthophoto without seeing the fits. All figures in this table are mean horizontal position discrepancies in meters. Four locations were subsequently measured at both dates and supplied the final fit in 2020. The three crossing locations were outside the four-point fit. The municipal acquisitions share a coordinate frame. The 2014 image has a second plausible stair boundary approximately half a meter away.

| Geographic placement | Four stair corners | Three paving crossings | All seven |
| --- | ---: | ---: | ---: |
| Mapped facade width | 4.13 | 4.58 | 4.32 |
| Five aerial ground controls | 0.74 | 0.34 | 0.57 |
| Four triangulated stair corners | 0.47 | 0.45 | 0.46 |

The four-corner fit measures 15.58 m across the outer bends and 10.38 m along the lowest straight front segment. The blind 2014 aerial gave 15.55 m and 10.20 m respectively. Its individual picks have roughly 3–5 resampled pixels of uncertainty. The 1981 plan reviewer measured a 14.4 m straight edge, which differs substantially from the photographed straight run. Its 2.9–3.4 m opening estimate also exceeds the reconstructed 2.70 m jamb-to-jamb width. Line identity, measurement uncertainty and later alterations limit comparisons to that plan. [2014 measurements and alternate boundary](2014-check.json) · [Per-point results and scales](independent-grade.json) · [2017 secondary check](2017-grade.json)

The original two-source comparison used only sites where both submitted reliefs had physical triangles. The three-way comparison further requires a hit on every one of the three surfaces. On its three common older-flight returns, original/five/four-control mean errors were 1.02/1.14/0.84 m. The final guarded mesh intersected 10 of 16 eligible older-flight returns at 0.88 m mean wall-normal error, zero within 25 cm. The 2018 observations had already been opened during earlier development. The window-height return filter can include other reflecting surfaces. This evidence does not establish decimeter wall placement across the entrance. [Per-acquisition paired coverage and depth](toe-grade.json) · [Actual exported surface grade](studio-surface.json)

## Inspect and reproduce

The local study file is `build/giannini-views/giannini-entrance-studio.glb`. The 35,014 triangles are distributed across three meshes of 20,000, 5,040 and 9,974 faces. Each oriented triangle in the re-opened GLB exactly matched the geographically transformed candidate at export precision. This is a partial exterior surface with neutral material and no photo textures. The 66-tile campus remains separately available in `build/berkeley-walking-survey-v4/campus.glb`. [Mesh packaging and scanner grade](studio-surface.json) · [Khronos validation](validation.json)

Use the existing Python geometry environment with `pycolmap==4.2.1`, the captured Berkeley flight crops and site manifests. The pinned photo solution can be fetched without downloading the entire original archive. The W09 and stair-check guides contain the commands for generating their inputs.

```sh
export PYTHONPATH=.
d=research/berkeley/giannini-views
python "$d/fetch.py"
python "$d/reconstruct.py"
python "$d/grade.py"
python "$d/aerial.py" 2020
python "$d/aerial.py" 2017
python "$d/aerial.py" 2014
python "$d/registration.py"
python "$d/grade_registration.py"
python "$d/grade_aerial.py"
python "$d/toe_fit.py"
python "$d/grade_registration.py" --include-toe
python "$d/independent_grade.py"
python "$d/studio_surface.py"
python -m pytest -q "$d/test_registration.py"
```

The optional `paving_view.py` reconstructs the ground-mosaic view used to digitize the five controls. It uses the published camera tracks to aid human alignment. Source and validation tracks share the bundle used to estimate camera poses. Public release rights for the original photo capture remain unverified. [Rebuild fingerprints](replay.json)

The same photometric rule transferred to a 96 m² ETH3D wall. Independent terrestrial scanners confirmed about two thirds of its newly covered samples within 5 cm. They also detected 2 and 309 additional prematurely blocked through-rays respectively. A separate Berkeley planar reconstruction produced cleaner connected patches at lower coverage and recovered fewer accurate sites. Those results distinguish useful measurement proposals from a completed exterior. [Unchanged-rule transfer](../../transfer/giannini-stereo/README.md) · [Independent physical grading](../../transfer/giannini-stereo/laser-results.md) · [Berkeley planar alternative](../giannini-planes/results.json)

On the smaller, 103.63 m² entrance front, 70 point marks in three input photographs supported a continuous mesh with a recessed door and two recessed windows. A reviewer marked a fourth photograph without seeing the predictions. The three opening outlines overlapped by 91–95%, and all six visible rear corners projected within five pixels. Its 669 triangles covered all 1,844 withheld sites in the portal. At 25 cm tolerance it recovered 118 additional sites over guarded stereo; at 5 cm it lost 377. The difference matters at walking distance, where the silhouette, the depth of a reveal and the relief of the stone can be assessed separately. [Three-bay model, labor and scores](../giannini-portal/README.md)

The same three-bay layout can use 32 points marked on a single input view if calibrated tracks already cover the wall and the recesses. A 77-triangle mesh fit from those inputs placed 8/9 opening corners and 4/6 visible rear corners within five pixels on a fresh oblique view. The four-mark detector variant reached 3/9 and 1/6 respectively. Both cheaper variants omit the trim bands. The unmarked capture views supply depth and earlier ground controls supply metric placement. These counts measure incremental facade annotation at one entrance. [Construction rules](../giannini-portal-budget/protocol.md) · [Camera and depth scores](../giannini-portal-budget/results.json) · [Fresh camera selected and marked independently](../giannini-portal-budget/fresh-camera.md)

The final guarded entrance was opened separately in Roblox Studio using local editable meshes. Studio built 35,014 triangles in three anchored MeshParts. Its world-axis dimensions were 63.88 × 48.21 × 76.18 studs and its native bounding box agreed with the GLB within 0.05 studs. This local edit-mode check uses the GLB’s positions, indices and 0.28 m/stud scale. It establishes engine scale and packaging for this entrance. To reopen it on macOS, run the following from the repository root. An already-open local copy has a Studio lock; use its existing window. [Native engine receipt](native-studio.json)

```sh
PYTHONPATH=. python research/berkeley/giannini-views/native_preview.py
/Applications/RobloxStudio.app/Contents/MacOS/RobloxStudio --task RunScript \
  --localPlaceFile "$PWD/build/giannini-views/studio-preview/Giannini Hall - Worldblox.rbxlx" \
  --runScriptFile "$PWD/research/berkeley/giannini-views/native_preview.luau"
```
