# Measuring window boundaries from calibrated views

We refitted rectangular opening boundaries on two real ETH3D courtyard elevations, then tested whether the same images support adding narrow frame members to the mesh. All methods use the three previously assigned source cameras for each elevation and the existing F17 detections. They require externally supplied metric camera poses. The experiment adds zero detector calls and requires zero manual construction points. The hand-marked labels belong exclusively to evaluation. [Official data and scanner archive](https://www.eth3d.net/datasets) · [Earlier reconstruction and splits](../eth3d-openings/README.md)

## Jamb, sill and head geometry

We detect line segments once per construction photograph and associate them to the expected four sides of each candidate. A line must have supported length, direction and distance from the projected side. We use calibrated projection and robust least squares to fit an upright rectangle to line observations from at least two cameras per side. One arm keeps the previous support plane fixed. The other estimates a normal offset and requires competing fits displaced by ±15 cm to have observably worse image residuals. This protects against the line-triangulation degeneracy studied by Liu et al. Our experiment uses OpenCV LSD and a constrained rectangle optimizer, not their full LIMAP implementation. [Primary line-mapping paper](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_3D_Line_Mapping_Revisited_CVPR_2023_paper.html) · [Fixed thresholds and split roles](protocol.json) · [Fitting implementation](fit_stereo.py)

| Metric | F17 baseline | In-plane boundary fit |
| --- | ---: | ---: |
| Gray wall, frontal camera, matched openings | 14/16 | 14/16 |
| Median / p90 corner miss, 54 visible corner observations | 11.34 / 24.97 px | 3.27 / 24.98 px |
| Median / p90 distance to independently scan-backed corner rays, 50 observations | 0.417 / 0.698 m | 0.170 / 0.698 m |
| Gray wall, new oblique camera, matched openings | 9/11 | 9/11 |
| Median / p90 corner miss, 30 visible corner observations | 19.88 / 31.10 px | 10.48 / 30.73 px |
| Median / p90 distance to independently scan-backed corner rays, 27 observations | 0.530 / 0.721 m | 0.369 / 0.716 m |

Eight of 14 gray-wall openings passed the fixed-plane line fit. None passed the stricter normal-depth estimator, so its output equals the starting geometry. On the brick elevation neither arched opening presented four straight sides in two cameras. The unchanged quads matched 2/3 unoccluded labeled bays in a new camera and 2/4 in an existing camera. Corner errors are measured at 1,000 px width. Reported counts refer to held-out view observations, and each camera can see several of the same physical corners. The in-plane gray-wall fit took 3.56 seconds locally, including loading photos and launching Python. The free-depth version took 5.43 seconds. [Per-attempt lines and rejections](opposite-locked.json) · [Free-depth receipts](opposite-free.json) · [Measured times](timing.json) · [All method/view grades](evaluation.json)

For 3D validation the evaluator independently projects **all 34,454,474 points** from the two aligned terrestrial scans into each evaluation camera. For a manually marked visible outer frame corner, it requires at least eight returns within 1.5 px and ≤12 cm between the 10th and 90th percentile optical depths. It intersects the evaluation ray with that median optical depth. Comparing the corresponding exported corner to this 3D point penalizes both transverse and depth errors. It differs from nearest-surface distance, which can remain small on the wrong section of flat wall. Corner clicks, camera pose and depth selection contribute error. Some points near glass are inherently ambiguous. Missing support is excluded, and the two modalities share ETH3D calibration. The scan is withheld from all construction steps. [Independent marks](heldout-corners.json) · [Per-ray coverage, depths and coordinates](scan-corners.json) · [Grader](grade_stereo.py)

## Which frame members deserve geometry?

The second experiment rectifies each observed opening, measures narrow pairs of opposite brightness gradients in the vertical and horizontal directions, checks support along both halves, and requires corroboration from another construction camera. Every accepted band emits two triangles over the central 80% of the visible span. The mesh includes its image-estimated in-plane width. No measured extrusion depth, recess, glass material or interior is available. Research on repeated facade elements motivated testing corroboration in other apertures. [Rodriguez et al., primary paper](https://www-sop.inria.fr/reves/Basilic/2018/RBDD18/rodriguez2018exploitingrepetitionsforibr.pdf) · [Initial strip protocol](mullion-protocol.json)

On the gray wall the initial method exported 45 strips over 14 hosts. An evaluator reopened the GLB and compared its projected members to independently labeled full-span mullions and transoms in each completely visible opening. Short upper-pane subdivisions do not meet the definition. The score checks orientation within 12° and cross-line center error within the larger of 3 px or 4% of opening span. All annotated openings enter the denominator, even if their host was absent. In the primary view 13 of 14 rated hosts had a generated aperture; in the oblique view 6 of 8 did. The remaining emitted geometry in other, unrated apertures is recorded separately. One other elevation produced six two-view candidate strips, without independent bar annotations. [Reference stations](mullion-labels.json) · [Actual strip coordinates and camera support](opposite-bars.json)

| Strip policy | Primary view, matches / 28 | Extra strips within rated hosts | Oblique view, matches / 16 | Extra strips within rated hosts |
| --- | ---: | ---: | ---: | ---: |
| Simple cross through opening center | 12 | 14 | 3 | 9 |
| Paired contrast observed in ≥2 cameras | 19 | 21 | 5 | 7 |
| Observed in all three cameras | 16 | 9 | 5 | 2 |
| Three cameras and repeated in two other compatible openings | 12 | 6 | 5 | 2 |

The three-camera filter reduced false strips, and the repetition rule discarded some real ones. The last two are post-hoc policy comparisons on the same views, so neither qualifies as an independently validated default. Narrow-frame geometry remains candidate-only. The fixed-plane outer-boundary experiment provided the stronger transfer. [Initial and center-cross outcomes](mullion-evaluation.json) · [Three-view filter](three-bar-evaluation.json) · [Repetition results](repeated-bar-evaluation.json) · [Filter provenance](consensus-protocol.json)

## Replay

Run from the Worldblox root after downloading the ETH3D courtyard undistorted and scanner archives and generating the F17 selective GLBs. Use the geometry environment with NumPy, OpenCV, SciPy, Shapely, Pillow and trimesh. The exact source/stage paths for the previous run appear in the earlier study. The working meshes belong under the ignored build directory.

    source_study=research/transfer/facade-stereo
    old_meshes=build/eth3d-courtyard/derived
    out="$old_meshes/facade-stereo"
    mkdir -p "$out"
    for group in first opposite; do
      for mode in locked free; do
        "$GEOMETRY_PYTHON" "$source_study/fit_stereo.py" --group "$group" --mode "$mode" --output "$source_study/$group-$mode.json" --mesh "$out/$group-$mode.glb"
      done
      "$GEOMETRY_PYTHON" "$source_study/mullions.py" --group "$group" --output "$source_study/$group-bars.json" --mesh "$out/$group-bars.glb"
    done
    "$GEOMETRY_PYTHON" "$source_study/grade_stereo.py" --out-dir "$out" --previous-mesh-dir "$old_meshes" --output "$out/evaluation.json" --laser "$out/scan-corners.json"
    "$GEOMETRY_PYTHON" "$source_study/grade_bars.py" --mesh "$out/opposite-bars.glb" --output "$out/mullion-evaluation.json"

To replay the filters, run consensus.py with the opposite-bars and opposite-locked JSON receipts, with or without --repeated. Supply the resulting recipe and GLB to grade_bars.py using --source-bars and --mesh.
